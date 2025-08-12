# -*- coding: utf-8 -*-
import math
import torch
from torch import nn
from torch import Tensor
from functools import partial
from typing import Optional, Union, Tuple, Sequence, Type
import torch.utils.checkpoint as checkpoint

from monai.utils import ensure_tuple_rep
from monai.networks.layers.factories import Act
from monai.networks.blocks import MLPBlock as Mlp
from monai.networks.layers import DropPath, trunc_normal_
from monai.networks.layers.utils import get_norm_layer, get_act_layer

from frbd.utils import create_object_from_config


class Detector(nn.Module):
    def __init__(
            self, embedding: dict,
            encoder: dict,
            feature_size: int,
            crop_size: Tuple[int, int] = (128, 128),
            max_dim_len: Tuple[int, int] = (32, 100),
            prefix_len: int = 32,
            dm_activation: str | tuple = None,
            with_absolute_position: bool = False,
    ) -> None:
        super().__init__()
        self.feature_size = feature_size
        self.max_dim_len = max_dim_len
        self.prefix_len = prefix_len
        self.crop_size = crop_size
        self.with_absolute_position = with_absolute_position

        if with_absolute_position:
            assert embedding.get('freq_vocab_size', None) is not None, \
                ("Absolute position is enabled, but the number of frequency chunks is not given. Please add a "
                 "`freq_vocab_size` key in the `embedding` dict for the Embedding module. ")

        if isinstance(dm_activation, str) and dm_activation.lower().strip() in ('none', ''):
            dm_activation = None
        if dm_activation is not None:
            dm_activation = get_act_layer(dm_activation)
        else:
            dm_activation = nn.Identity()

        self.embedding = Embedding(**embedding)

        num_pred_heads = self.embedding.num_pred_heads
        self.num_pred_heads = num_pred_heads
        assert num_pred_heads == 4, "Currently, only 4 pred heads are supported."
        num_relative_positions_ = (
                num_pred_heads * num_pred_heads +
                4 * num_pred_heads * prefix_len +
                3 * (2 * prefix_len - 1) +
                (2 * max_dim_len[0] - 1) * (2 * max_dim_len[1] - 1)
        )
        num_relative_positions = encoder.get('num_relative_positions', num_relative_positions_)
        assert num_relative_positions == num_relative_positions_, \
            (f'num_relative_positions should be equal to {num_relative_positions_} if given, '
             f'but got {num_relative_positions}')
        encoder['num_relative_positions'] = num_relative_positions
        self.encoder = TransformerEncoder(**encoder)

        self.cls_head = nn.Linear(self.feature_size, 2)
        self.dm_head = nn.Sequential(nn.Linear(self.feature_size, 1), dm_activation)
        self.cnt_head = nn.Linear(self.feature_size, 6)
        self.prefix_cls_head = nn.Linear(self.feature_size, 2)
        self.crop_cls_head = nn.Linear(self.feature_size, 2)
        self.crop_seg_head = nn.Linear(self.feature_size, 2 * math.prod(self.crop_size))

    def forward(
            self,
            x: Tensor | Sequence[Tensor],
            prefixes: Tensor = None,
            positions: Tensor | tuple[Tensor, Tensor] = None,
            mask: Optional[Tensor] = None
    ) -> Tuple[Tensor, ...]:
        """
        :param x: 输入的 `x` 为 crop 构成的序列: 第一阶段模型判断为可能存在信号的 crop 构成的序列. `x` 的形状为 (B, L, 1, H, W).
        其中 B 为输入的 batch 大小, L 为拼接好的序列的长度 (batch 中的序列 pad 到相同的长度), H, W 分别为 crop 图像的宽度和高度.
        :param prefixes: 它是由各个频率范围在时间方向上平均, 标准差等运算得到的特征向量序列. 形状为 (B, P, d), 其中 P 为前缀序列的长度.
        :param positions: 如果 with_absolute_position 为 False, 表示线性化后的相对位置. 形状为 (B, L+P+3, L+P+3).
        加 3 是因为我们会固定地为每个序列前面再添加 3 个 token. 否则, 这表示绝对位置与相对位置组成的元组.
        由于 CLS 等特殊 token 和 prefix token 总是按照相同的顺序排列, 因此不为他们设计绝对位置.
        从而绝对位置是一个形状为 (B, L) 的整形数组, 其中每个元素表示一个 crop token 在序列中的位置.
        :param mask: 适用于 self-attention 计算的 mask. 形状为 (B, L+3, L+3).
        :return: 使用 Transformer 模型抽取特征后的序列, 形状为 (B, L+3, d)
        """

        if isinstance(x, (tuple, list)):
            if len(x) > 3:
                x, prefixes, positions, mask = x
            else:
                x, prefixes, positions = x

        if isinstance(positions, Tensor):
            positions = (None, positions)

        batch_size = x.shape[0]
        x = self.embedding(prefixes, x, positions[0])
        x = self.encoder(x, positions[1], mask)   # (B, L+P+3, d)

        cls_head_feat = x[:, 0]  # (B, d)
        dm_head_feat = x[:, 1]   # (B, d)
        cnt_head_feat = x[:, 2]  # (B, d)   # 无论是否有 cnt_head, 都要输出, 该特征总是存在的(下标不会越界，但不一定有意义）
        n = self.num_pred_heads
        prefix_cls_head_feat = x[:, n:(n+self.prefix_len)]  # (B, P, d), where P = prefix_len
        crop_feat = x[:, n+self.prefix_len:]  # (B, L, d)

        cls_pred = self.cls_head(cls_head_feat)  # (B, 2)
        dm_pred = self.dm_head(dm_head_feat)     # (B, 1)
        prefix_cls_pred = self.prefix_cls_head(prefix_cls_head_feat)  # (B, P, 2)
        crop_cls_pred = self.crop_cls_head(crop_feat)  # (B, L, 2)
        crop_seg_pred = self.crop_seg_head(crop_feat)  # (B, L, 2*H*W)
        crop_seg_pred = torch.reshape(crop_seg_pred, (batch_size, -1, 2, *self.crop_size))  # (B, L, 2, H, W)
        cnt_logits = self.cnt_head(cnt_head_feat)
        return cls_pred, dm_pred, cnt_logits, prefix_cls_pred, crop_cls_pred, crop_seg_pred

    def freeze_partial_weights(self, freeze):
        self.embedding.freeze_partial_weights(freeze)


class Embedding(nn.Module):
    def __init__(self,
                 embeddings_size: int = 768,
                 added_tokens: Optional[str] = None,
                 prefix_feature_size: int = 32,
                 prefix_hidden_sizes: list[int] = None,
                 prefix_hidden_activation: str = 'relu',
                 freq_vocab_size: int = None,  # 如果为 None, 则表示不启用频率的绝对位置编码. 否则, 指定为频率的分段数目.
                 crop_embedding_args: Optional[dict] = None,
                 crop_embedding_class: str = 'VGG11Embedding',
                 crop_embedding_package: str = '.model.vgg',
                 freeze_crop_embedding: bool = True, ):
        super().__init__()
        self.freeze_crop_embeddings = freeze_crop_embedding
        if added_tokens is None:
            added_tokens = ['CLS', 'DM', 'CNT', 'BLK']
        if prefix_hidden_sizes is None:
            prefix_hidden_sizes = [embeddings_size]

        self.num_pred_heads = len(added_tokens)
        self.prefix_feature_size = prefix_feature_size
        self.crop_embedding = create_object_from_config(
            {'name': crop_embedding_class, 'args': crop_embedding_args or {}}, package=crop_embedding_package)
        if freq_vocab_size is not None:
            self.crop_positions = nn.Embedding(freq_vocab_size, embeddings_size)
        else:
            self.crop_positions = None
        self.head_embedding = nn.Embedding(self.num_pred_heads, embeddings_size)
        self.prefix_embedding = nn.Sequential()

        for hidden_size in prefix_hidden_sizes[:-1]:
            self.prefix_embedding.append(nn.Linear(prefix_feature_size, hidden_size))
            self.prefix_embedding.append(get_act_layer(prefix_hidden_activation))
            prefix_feature_size = hidden_size
        self.prefix_embedding.append(nn.Linear(prefix_feature_size, prefix_hidden_sizes[-1]))
        self.freeze_partial_weights(freeze_crop_embedding)

    def forward(self, prefix: Tensor, x: Tensor, x_freq_positions: Tensor | None) -> Tensor:
        # shape(x) = (batch_size, seq_len, 1, H, W)
        # shape(prefix) = (batch_size, prefix_len, prefix_feature_size)
        # shape(x_freq_positions) = (batch_size, seq_len)
        batch_size, seq_len = x.shape[:2]
        x = torch.flatten(x, 0, 1)  # (N, 1, H, W), where N = batch_size * seq_len
        x = self.crop_embedding(x)  # (N, feature_size)
        x = torch.unflatten(x, 0, (batch_size, seq_len))  # (batch_size, seq_len, embeddings_size)
        if self.crop_positions is not None:
            assert x_freq_positions is not None, "Expecting freq positions for each crop"
            x = x + self.crop_positions(x_freq_positions)
        h = self.head_embedding.weight  # (num_pred_heads, embeddings_size)
        h = h.unsqueeze(0)  # (1, num_pred_heads, embeddings_size)
        h = h.expand(batch_size, -1, -1)
        p = self.prefix_embedding(prefix)   # (batch_size, prefix_len, embeddings_size)
        x = torch.cat([h, p, x], dim=1)  # (batch_size, num_pred_heads + prefix_len + seq_len, embeddings_size)
        return x

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_crop_embeddings and mode:
            if not hasattr(self.crop_embedding, 'freeze_partial_weights'):
                self.crop_embedding.eval()
            # 否则的话, 只能依赖子模块自己定义好的 train 方法对 freeze 的子模块设置为 eval 状态.
        return self

    def freeze_partial_weights(self, freeze: bool = True):
        self.freeze_crop_embeddings = freeze

        if hasattr(self.crop_embedding, 'freeze_partial_weights'):
            self.crop_embedding.freeze_partial_weights(freeze)
        else:
            for child in self.crop_embedding.children():
                for param in child.parameters():
                    param.requires_grad = not freeze


class TransformerEncoder(nn.Module):
    def __init__(
            self,
            num_blocks: int,
            feature_size: int,
            num_relative_positions: int,
            mlp_ratio: float = 4.,
            qkv_bias: bool = True,
            num_heads: Union[int, Sequence[int]] = 8,
            act_layer: Union[str, tuple] = 'gelu',
            attn_drop_rate: float = 0.0,
            embed_drop_rate: float = 0.0,
            proj_drop_rate: float = 0.0,
            path_drop_rate: float = 0.0,
            output_norm: Union[str, tuple, Type[None]] = None,
            output_norm_args: Optional[dict] = None,
            attn_offset_softmax: Optional[float] = None,
            use_checkpoint: bool = False,
    ):
        super().__init__()
        num_heads = ensure_tuple_rep(num_heads, num_blocks)
        # assert len(max_seq_len) == 2

        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.feature_size = feature_size
        # self.max_seq_len = max_seq_len
        self.num_relative_positions = num_relative_positions
        self.use_checkpoint = use_checkpoint

        dpr = [x.item() for x in torch.linspace(0.0, path_drop_rate, self.num_blocks)]
        self.blocks = nn.ModuleList([
            TransformerBlock(
                feature_size=self.feature_size,
                num_heads=self.num_heads[i],
                num_relative_positions=self.num_relative_positions,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop_rate,
                proj_drop=proj_drop_rate,
                path_drop=dpr[i],
                act_layer=act_layer,
                attn_offset_softmax=attn_offset_softmax,
                use_checkpoint=use_checkpoint,
            ) for i in range(self.num_blocks)
        ])

        if output_norm is not None:
            self.norm = get_norm_layer(output_norm, output_norm_args or {})
        else:
            self.norm = nn.Identity()

        self.embed_drop = nn.Dropout(p=embed_drop_rate)

    def forward(self, x: Tensor, p: Tensor, mask: Optional[Tensor] = None):
        """
        :param x: token embeddings of shape: (b, n, d)
        :param p: linearized position embeddings of shape: (b, n, n)
        :param mask: attention masks for the input sequences. Shape: (b, n, n)
        :return:
        """
        x = self.embed_drop(x)
        for block in self.blocks:
            x = block(x, p, mask)
        x = self.norm(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(
            self,
            feature_size: int,
            num_heads: int,
            num_relative_positions: int,
            mlp_ratio: float = 4.0,
            qkv_bias: bool = True,
            attn_drop: float = 0.0,
            proj_drop: float = 0.0,
            path_drop: float = 0.0,
            act_layer: str = "GELU",
            attn_offset_softmax: Optional[float] = None,
            use_checkpoint: bool = False,
    ) -> None:
        """
        Args:
            feature_size: number of feature channels.
            num_heads: number of attention heads.
            mlp_ratio: ratio of mlp hidden dim to embedding dim.
            qkv_bias: add a learnable bias to query, key, value.
            proj_drop: dropout rate.
            attn_drop: attention dropout rate.
            path_drop: stochastic depth rate.
            act_layer: activation layer.
            use_checkpoint: use gradient checkpointing for reduced memory usage.
        """

        super().__init__()
        self.feature_size = feature_size
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.use_checkpoint = use_checkpoint
        self.pre_attn_norm = nn.LayerNorm(feature_size)
        self.attn = SelfAttention(
            feature_size=feature_size,
            num_heads=num_heads,
            num_relative_positions=num_relative_positions,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            offset_softmax=attn_offset_softmax,
        )

        self.drop_path = DropPath(path_drop) if path_drop > 0.0 else nn.Identity()
        self.pre_mlp_norm = nn.LayerNorm(feature_size)
        mlp_hidden_dim = int(feature_size * mlp_ratio)
        self.mlp = Mlp(hidden_size=feature_size, mlp_dim=mlp_hidden_dim, act=act_layer, dropout_rate=proj_drop)

    def forward(self, x: Tensor, p: Tensor, mask: Optional[Tensor] = None):
        # shape(x) = (b, n, d), where b is the batch size, n is the number of tokens, d is the feature dimension.
        # shape(mask) = (b, n, n): masked values are -100.0 and unmasked values are 0.0.
        shortcut = x
        x = self.token_mix(x, p, mask)
        x = shortcut + self.drop_path(x)
        shortcut = x
        x = self.channel_mix(x)
        x = shortcut + self.drop_path(x)
        return x

    def token_mix(self, x, p, mask):
        if self.use_checkpoint:
            x = checkpoint.checkpoint(self.attn_mix, x)
        else:
            x = self.attn_mix(x, p, mask)
        return x

    def channel_mix(self, x):
        if self.use_checkpoint:
            x = checkpoint.checkpoint(self.mlp_mix, x)
        else:
            x = self.mlp_mix(x)
        return x

    def attn_mix(self, x, p, mask):
        x = self.pre_attn_norm(x)
        x = self.attn(x, p, mask)
        return x

    def mlp_mix(self, x):
        x = self.pre_mlp_norm(x)
        x = self.mlp(x)
        return x


class SelfAttention(nn.Module):
    def __init__(
            self,
            feature_size: int,
            num_heads: int,
            num_relative_positions: int,
            qkv_bias: bool = False,
            attn_drop: float = 0.0,
            proj_drop: float = 0.0,
            offset_softmax: Optional[float] = None,
    ) -> None:
        """
        Args:
            feature_size: number of feature channels.
            num_heads: number of attention heads.
            qkv_bias: add a learnable bias to query, key, value.
            attn_drop: attention dropout rate.
            proj_drop: dropout rate of output.
        """

        super().__init__()
        assert (feature_size % num_heads) == 0, "feature dimension must be divisible by num_heads"
        head_dim = feature_size // num_heads

        self.feature_size = feature_size
        # self.max_seq_len = max_seq_len
        self.num_relative_positions = num_relative_positions
        self.num_heads = num_heads
        self.scale = head_dim ** (-0.5)

        # 逻辑上, 一个 query 与一个长度为 L 的 key 序列进行相对位置计算时, 可能出现相对位置数为 2 * L - 1,
        # 这是因为, 可能的相对位置有 -(L-1), ..., -1, 0, 1, 2, ..., (L-1), 即 2 * (L-1) + 1 = 2 * L - 1 个.
        # 对每个相对位置, 我们使用一个长度为 num_heads 的向量来表示相对位置编码.
        # 实际上, 在这里参考了 Swin Transformer 的实现, 相对位置编码的含义是, 使用的是非归一化的 attention 分数需要附加的 bias.
        # 为了避免在计算中进行数据的 transpose, 我们这里将特征维放在首维度.
        # num_relative_positions = (2 * self.max_seq_len[0] - 1) * (2 * self.max_seq_len[1] - 1)
        self.relative_position_bias = nn.Parameter(torch.zeros(num_heads, num_relative_positions))

        self.qkv = nn.Linear(feature_size, feature_size * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(feature_size, feature_size)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias, std=0.02)

        if not offset_softmax:
            self.softmax = nn.Softmax(dim=-1)
        else:
            self.softmax = partial(softmax_n, dim=-1, n=offset_softmax)

    def forward(self, x, p, mask):
        """
        :param x: batch of input sequence features. Expected shape is (b, n, c), where b is the batch size,
        n is the sequence length, and c is the number of channels (features).
        :param p: linearized position with shape (b, n, n), 其中 b[k, i, j] 表示第 k 个 batch 中第 i 个 token 与第 j 个 token 的相对位置.
        :param mask: attention masks for each token. Shape: (b, n, n)
        :return:
        """
        b, n, c = x.shape  # batch size, sequence length, and the number of channels (features)
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # shape: (b, num_heads, n, feat)
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)  # (b, h, n, n)
        relative_position_bias = self.relative_position_bias[:, p]  # (h, b, n, n)
        relative_position_bias = relative_position_bias.transpose(1, 0)  # (b, h, n, n)
        attn = attn + relative_position_bias  # (b, h, n, n)
        if mask is not None:
            attn = attn + mask.unsqueeze(1)
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def softmax_n(x: Tensor, n: Optional[float] = None, dim: Optional[int] = None) -> Tensor:
    r"""
    $\text(softmax)_n(x_i) = exp(x_i) / (n + \sum_j exp(x_j))$

    Note: softmax_n, with fixed input, is _not_ shift-symmetric when n != 0, and we must account for this.
    Normally when computing a softmax, the maxes are subtracted from the inputs for numeric stability.
    """

    if n is None:
        n = 0.
    if dim is None:
        dim = -1
    shift = x.max(dim=dim, keepdim=True).values.detach()
    numerator = torch.exp(x - shift)
    output = numerator / (n * torch.exp(-shift) + numerator.sum(dim=dim, keepdim=True))
    return output


def compute_attention_mask(seq_mask: Tensor, unmasked: float = 0.0, masked: float = -100.0):
    # seq_mask: a tensor of booleans of shape (B, L), where B is the batch size and L is the sequence length.
    assert seq_mask.dtype == torch.bool
    batch_size, seq_len = seq_mask.shape
    mask = torch.empty(batch_size, seq_len, seq_len, dtype=torch.float32, device=seq_mask.device)  # (B, L, L)
    row = seq_mask.unsqueeze(2)  # (B, L, 1)
    col = seq_mask.unsqueeze(1)  # (B, 1, L)
    mask.masked_fill_(torch.logical_and(row, col), unmasked)
    mask.masked_fill_(torch.logical_or(torch.logical_not(row), torch.logical_not(col)), masked)
    return mask


Act.add_factory_callable("softplus", lambda: nn.modules.Softplus)
