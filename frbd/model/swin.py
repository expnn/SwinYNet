# -*- coding: utf-8 -*-
import numpy as np
import torch
from torch import nn
import collections
import torch.nn.functional as functor
import torch.utils.checkpoint as checkpoint
from einops import rearrange
from functools import lru_cache
from monai.networks.blocks import PatchEmbed, UnetOutBlock, UnetrBasicBlock, UnetrUpBlock, MLPBlock as Mlp
from monai.networks.layers import DropPath, trunc_normal_
from typing import Sequence, Union, Type, Literal
from monai.utils import ensure_tuple_rep
from monai.networks.layers.utils import get_act_layer

from frbd.model.transformer import TransformerEncoder
from frbd.data.tools import RelativePositionTableBuilder


class SwinYNetDetector(nn.Module):
    def __init__(
            self,
            img_size: Union[Sequence[int], int],
            in_channels: int = 1,
            out_channels: int = 2,
            patch_size: Union[Sequence[int], int] = 4,
            window_size: Union[Sequence[int], int] = 16,
            depths: Sequence[int] = (2, 2, 2, 2),
            num_heads: Sequence[int] = (2, 6, 12, 24),
            feature_size: int = 12,
            norm_name: Union[tuple, str] = "instance",
            drop_rate: float = 0.0,
            attn_drop_rate: float = 0.0,
            dropout_path_rate: float = 0.0,
            normalize: bool = True,
            max_crop_seq_len: int = 124,
            freeze_swin_unetr: bool = False,
            composite_kwargs: dict = None,
            max_time_segments: int = 120,
            num_freq_segments: int = 32,
            prefix_feature_size: int = None,
            prefix_hidden_sizes: int = None,
            prefix_hidden_activation: str = 'relu',
            add_freq_embedding: bool = True,
            use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        assert img_size[1] % num_freq_segments == 0, \
            (f"frequency size ({img_size[1]}) should be divisible by "
             f"the number of frequency segments ({num_freq_segments})")

        self.time_dim_size, self.freq_dim_size = img_size
        self.max_crop_seq_len = max_crop_seq_len
        self.num_freq_segments = num_freq_segments
        self.freq_segment_size = img_size[1] // num_freq_segments
        spatial_dims = len(img_size)
        patch_size = ensure_tuple_rep(patch_size, spatial_dims)
        self.freeze_swin_unetr = freeze_swin_unetr
        added_tokens = ['CLS', 'DM', 'CNT', 'BLK']
        num_pred_heads = len(added_tokens)
        self.num_pred_heads = num_pred_heads

        mid_feat_dim = feature_size * (2 ** len(depths))
        self.cells = tuple(x // (p * 2 ** len(depths)) for x, p in zip(img_size, patch_size))  # 总共有多少个 cell
        self.cell_size = tuple((p * 2 ** len(depths) for p in patch_size))  # 每个 cell 的大小

        self.enc_dec = SwinUNETR(
            img_size=img_size, in_channels=in_channels, out_channels=out_channels, patch_size=patch_size,
            window_size=window_size, depths=depths, num_heads=num_heads, feature_size=feature_size,
            norm_name=norm_name, drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
            dropout_path_rate=dropout_path_rate, normalize=normalize, use_checkpoint=use_checkpoint,
            spatial_dims=spatial_dims,
        )

        # Embeddings:
        #   - Position Embedding:
        if add_freq_embedding:
            self.crop_positions = nn.Embedding(num_freq_segments, mid_feat_dim)
        else:
            self.crop_positions = None

        #   - Head Embedding:
        self.head_embedding = nn.Embedding(self.num_pred_heads, mid_feat_dim)

        #   - Prefix Embedding:
        if prefix_feature_size is None:
            prefix_feature_size = 2 * self.freq_segment_size
        if prefix_hidden_sizes is None:
            prefix_hidden_sizes = [mid_feat_dim]
        self.prefix_embedding = nn.Sequential()
        prev_hidden_size = prefix_feature_size
        for hidden_size in prefix_hidden_sizes[:-1]:
            self.prefix_embedding.append(nn.Linear(prev_hidden_size, hidden_size))
            self.prefix_embedding.append(get_act_layer(prefix_hidden_activation))
            prev_hidden_size = hidden_size
        self.prefix_embedding.append(nn.Linear(prefix_feature_size, prefix_hidden_sizes[-1]))

        # crop sequence encoder
        assert num_pred_heads == 4, "Currently, only 4 pred heads are supported."
        num_relative_positions_ = (
                num_pred_heads * num_pred_heads +
                4 * num_pred_heads * num_freq_segments +
                3 * (2 * num_freq_segments - 1) +
                (2 * max_time_segments - 1) * (2 * num_freq_segments - 1)
        )
        if composite_kwargs is None:
            composite_kwargs = dict(num_blocks=4, feature_size=mid_feat_dim)
        num_relative_positions = composite_kwargs.get('num_relative_positions', num_relative_positions_)
        assert num_relative_positions == num_relative_positions_, \
            (f'num_relative_positions should be equal to {num_relative_positions_} if given, '
             f'but got {num_relative_positions}')
        assert mid_feat_dim == composite_kwargs['feature_size'], \
            (f'feature_size should be equal to {mid_feat_dim} if given, '
             f'but got {composite_kwargs["feature_size"]}')
        composite_kwargs['num_relative_positions'] = num_relative_positions
        self.composite = TransformerEncoder(**composite_kwargs)
        self.position_table_builder = RelativePositionTableBuilder(
            max_crop_len=max_crop_seq_len,
            head_len=num_pred_heads,
            max_freq_segments=num_freq_segments,
            max_time_segments=max_time_segments,
            with_absolute_position=False,
            freq_first=False,
        )

        self.classifier = nn.Linear(mid_feat_dim, 2)
        self.dm_regressor = nn.Linear(mid_feat_dim, 1)
        self.counter = nn.Linear(mid_feat_dim, 6)  # 目前最多模拟 5 个信号. 添加一个无信号, 因此总共 6 个类.
        self.prefix_classifier = nn.Linear(mid_feat_dim, 2)
        self.cell_classifier = nn.Conv2d(mid_feat_dim, out_channels=2, kernel_size=1)
        self.crop_classifier = nn.Linear(mid_feat_dim, 2)
        self.crop_segmentor = nn.Linear(mid_feat_dim, 2 * np.prod(self.cell_size))

        self.freeze_partial_weights(self.freeze_swin_unetr)

    def forward(self, x):
        # x: (B, 1, H0, W0)
        # 当且仅当以下所有条件满足时, 才启用梯度计算.
        #   1. 运行上下文启动了梯度计算;
        #   2. 模型处于 training 模式;
        #   3. 模型没有处于 freeze_swin_unetr 模式 (冻结 SwinUNETR 子模型的参数).
        enable_grad = torch.is_grad_enabled() and self.training and not self.freeze_swin_unetr
        with torch.set_grad_enabled(enable_grad):
            cell_feat, seg_logits = self.enc_dec(x)  # (B, d, H, W), (B, 2, H0, W0)
            cell_cls_logits = self.cell_classifier(cell_feat)  # (B, 2, H, W)

            with torch.no_grad():
                cell_cls_prob = torch.softmax(cell_cls_logits.detach(), dim=1)  # (B, 2, H, W)
                batch_size, _, height, width = cell_cls_prob.shape
                cell_cls_prob = cell_cls_prob[:, 1].flatten(start_dim=1)  # (B, H * W)
                _, linear_indices = cell_cls_prob.topk(self.max_crop_seq_len, largest=True)  # (B, L)
                row_idxes = torch.div(linear_indices, width, rounding_mode='floor')  # linear_indices//width
                col_idxes = torch.remainder(linear_indices, width)  # linear_indices%width
                coords = (
                    torch.arange(batch_size, device=x.device).unsqueeze(dim=-1),  # (B, 1)
                    row_idxes,  # (B, L), where L = self.topk
                    col_idxes,  # (B, L)
                )
                relative_positions = self.position_table_builder.build_batch(coords)

            # 每个 crop 的 embedding
            e = cell_feat.permute(0, 2, 3, 1)  # (B, H, W, d)
            e = e[coords]  # (B, L, d)

        if self.crop_positions is not None:
            e = e + self.crop_positions(col_idxes)

        # 添加的特殊 token 的 embedding
        h = self.head_embedding.weight  # (num_pred_heads, embeddings_size)
        h = h.unsqueeze(0)  # (1, num_pred_heads, embeddings_size)
        h = h.expand(batch_size, -1, -1)

        # 前缀的 embedding
        prefix_mean = x.mean(dim=2).squeeze(1)  # (B, F0)
        prefix_std = x.std(dim=2).squeeze(1)  # (B, F0)
        prefix = torch.cat([
            prefix_mean.unflatten(1, (self.num_freq_segments, self.freq_segment_size)),  # (B, F, d)
            prefix_std.unflatten(1, (self.num_freq_segments, self.freq_segment_size))],  # (B, F, d)
            dim=-1)  # (B, F, 2d)
        p = self.prefix_embedding(prefix)  # (batch_size, prefix_len, embeddings_size)
        x = torch.cat([h, p, e], dim=1)  # (batch_size, num_pred_heads + prefix_len + seq_len, d)

        # 通过 Transformer Encoder 进行编码
        x = self.composite(x, relative_positions)

        # 从编码后的序列中抽取出预测信息
        n = self.num_pred_heads
        cls_feat = x[:, 0]
        dm_feat = x[:, 1]
        cnt_feat = x[:, 2]
        prefix_cls_feat = x[:, n:(n + self.num_freq_segments)]  # (B, P, d), where P = prefix_len
        cell_feat = x[:, n + self.num_freq_segments:]  # (B, L, d)

        cls_logits = self.classifier(cls_feat)  # (B, 2)
        dm_value = self.dm_regressor(dm_feat)   # (B, 1)
        cnt_logits = self.counter(cnt_feat)  # (B, 6)
        prefix_cls_logits = self.prefix_classifier(prefix_cls_feat)  # (B, P, 2)
        prefix_cls_logits = prefix_cls_logits.permute(dims=(0, 2, 1))  # (B, 2, P)
        crop_cls_logits = self.crop_classifier(cell_feat)  # (B, L, 2)
        crop_seg_logits = self.crop_segmentor(cell_feat)   # (B, L, 2 * H * W)
        crop_seg_logits = torch.unflatten(crop_seg_logits, dim=2, sizes=(2, *self.cell_size))  # (B, L, 2, H, W)
        return (cls_logits, dm_value, cnt_logits, prefix_cls_logits, crop_cls_logits, crop_seg_logits,
                cell_cls_logits, seg_logits, coords)

    def train(self, mode: bool = True):
        super().train(mode)

        # 如果设置了冻结 SwinUNETR 模型部分的参数, 则该子模块应该被设置为 eval 模式.
        if self.freeze_swin_unetr and mode:
            self.cell_classifier.eval()
            self.enc_dec.eval()
        return self

    def freeze_partial_weights(self, freeze: bool = True):
        self.freeze_swin_unetr = freeze
        for p in self.enc_dec.parameters(recurse=True):
            p.requires_grad = not freeze
        for p in self.cell_classifier.parameters(recurse=True):
            p.requires_grad = not freeze


class SwinTransformerPooling(nn.Module):
    def __init__(
            self,
            image_size: Sequence[int] = (120, 32),
            in_channels: int = 192,
            out_channels: Sequence[int] = (384, 512),
            depths: Sequence[int] = (2, 2),
            heads: Sequence[int] = (24, 32),
            window_size: Union[Sequence[int], int] = 16,
            pooler_layers: int = 4,
            pooler_heads: int = 16,
            drop_rate: float = 0.0,
            attn_drop_rate: float = 0.0,
            dropout_path_rate: float = 0.0,
            use_checkpoint: bool = True,
    ):
        super().__init__()

        num_stages = len(depths)
        window_size = ensure_tuple_rep(window_size, num_stages)
        heads = ensure_tuple_rep(heads, num_stages)
        out_channels = ensure_tuple_rep(out_channels, num_stages)
        dpr = [x.item() for x in torch.linspace(0, dropout_path_rate, sum(depths))]

        self.downsample = nn.Sequential()
        self.in_channels = in_channels
        self.image_size = image_size

        feat_dim = self.in_channels
        for i in range(num_stages):
            self.downsample.append(
                BasicLayer(
                    dim=feat_dim,
                    depth=depths[i],
                    num_heads=heads[i],
                    window_size=window_size,
                    drop_path=dpr[sum(depths[:i]): sum(depths[: i + 1])],
                    mlp_ratio=4.0,
                    qkv_bias=True,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    downsample='conv',
                    downsample_size=out_channels[i],
                    use_checkpoint=use_checkpoint,
                )
            )
            feat_dim = out_channels[i]

        # Four queries: cls, dm, #pulse, blank (not used)
        self.query = nn.Parameter(torch.randn(1, 4, feat_dim))
        num_tokens = np.prod(self.image_size) // (4 ** len(depths))
        # 计算 dm 值应该需要频率维度的绝对位置. 因此这里采用绝对位置编码方案.
        self.position_embeddings = nn.Parameter(torch.randn(num_tokens, feat_dim))

        self.composite = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=out_channels[-1],
                nhead=pooler_heads,
                dim_feedforward=feat_dim * 4,
                activation=nn.GELU()
            ),
            num_layers=pooler_layers,
            enable_nested_tensor=False,
        )

        self.out_channels = out_channels[-1]

    def forward(self, x):
        x = rearrange(x, 'b c h w -> b h w c')
        x = self.downsample(x)  # (B, 30, 8, d)
        x = torch.flatten(x, start_dim=1, end_dim=2)  # (B, 240, d)
        x = x + self.position_embeddings.unsqueeze(0)
        query = self.query.expand(x.shape[0], 4, -1)
        seq_feat = torch.cat((query, x), dim=1)  # (B, 244, d)
        seq_feat = self.composite(seq_feat)
        cls_feat = seq_feat[:, 0]  # (B, d)
        dm_feat = seq_feat[:, 1]   # (B, d)
        cnt_feat = seq_feat[:, 2]  # (B, d)
        return cls_feat, dm_feat, cnt_feat


class SwinUNETR(nn.Module):
    def __init__(
            self,
            img_size: Union[Sequence[int], int],
            in_channels: int,
            out_channels: int,
            patch_size: Union[Sequence[int], int] = 4,
            window_size: Union[Sequence[int], int] = 16,
            depths: Sequence[int] = (2, 2, 2, 2),
            num_heads: Sequence[int] = (2, 6, 12, 24),
            feature_size: int = 12,
            norm_name: Union[tuple, str] = "instance",
            drop_rate: float = 0.0,
            attn_drop_rate: float = 0.0,
            dropout_path_rate: float = 0.0,
            normalize: bool = True,
            use_checkpoint: bool = False,
            spatial_dims: int = 2,
    ) -> None:
        """
        Args:
            img_size: dimension of input image.
            in_channels: dimension of input channels.
            out_channels: dimension of output channels.
            feature_size: dimension of network feature size.
            depths: number of layers in each stage.
            num_heads: number of attention heads.
            norm_name: feature normalization type and arguments.
            drop_rate: dropout rate.
            attn_drop_rate: attention dropout rate.
            dropout_path_rate: drop path rate.
            normalize: normalize output intermediate features in each stage.
            use_checkpoint: use gradient checkpointing for reduced memory usage.
            spatial_dims: number of spatial dims.

        Examples::

            # for 3D single channel input with size (96,96,96), 4-channel output and feature size of 48.
            >>> net = SwinUNETR(img_size=(96,96,96), in_channels=1, out_channels=4, feature_size=48)

            # for 3D 4-channel input with size (128,128,128), 3-channel output and (2,4,2,2) layers in each stage.
            >>> net = SwinUNETR(img_size=(128,128,128), in_channels=4, out_channels=3, depths=(2,4,2,2))

            # for 2D single channel input with size (96,96), 2-channel output and gradient checkpointing.
            >>> net = SwinUNETR(img_size=(96,96), in_channels=3, out_channels=2, use_checkpoint=True, spatial_dims=2)

        """

        super().__init__()

        # noinspection PyUnresolvedReferences
        if isinstance(img_size, collections.abc.Sequence):
            spatial_dims = len(img_size)
        img_size = ensure_tuple_rep(img_size, spatial_dims)
        patch_size = ensure_tuple_rep(patch_size, spatial_dims)
        window_size = ensure_tuple_rep(window_size, spatial_dims)

        if not (spatial_dims == 2 or spatial_dims == 3):
            raise ValueError("spatial dimension should be 2 or 3.")

        for m, p in zip(img_size, patch_size):
            assert m % p == 0, "input image size (img_size) should be divisible by patch size."
            m /= p
            if m % (2 ** len(depths)) != 0:
                raise ValueError("input image size (img_size) should be divisible by stage-wise image resolution.")

        if not (0 <= drop_rate <= 1):
            raise ValueError("dropout rate should be between 0 and 1.")

        if not (0 <= attn_drop_rate <= 1):
            raise ValueError("attention dropout rate should be between 0 and 1.")

        if not (0 <= dropout_path_rate <= 1):
            raise ValueError("drop path rate should be between 0 and 1.")

        if feature_size % 12 != 0:
            raise ValueError("feature_size should be divisible by 12.")

        self.normalize = normalize

        self.swinViT = SwinTransformer(
            in_chans=in_channels,
            embed_dim=feature_size,
            window_size=window_size,
            patch_size=patch_size,
            depths=depths,
            num_heads=num_heads,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=dropout_path_rate,
            norm_layer=nn.LayerNorm,
            use_checkpoint=use_checkpoint,
            spatial_dims=spatial_dims,
        )

        self.encoder1 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )

        self.encoder2 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=feature_size,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )

        self.encoder3 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=2 * feature_size,
            out_channels=2 * feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )

        self.encoder4 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=4 * feature_size,
            out_channels=4 * feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )

        self.encoder10 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=16 * feature_size,
            out_channels=16 * feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )

        self.decoder5 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=16 * feature_size,
            out_channels=8 * feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=True,
        )

        self.decoder4 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=True,
        )

        self.decoder3 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=True,
        )

        self.decoder2 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=True,
        )

        self.decoder1 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=feature_size,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=patch_size,
            norm_name=norm_name,
            res_block=True,
        )

        self.out = UnetOutBlock(
            spatial_dims=spatial_dims, in_channels=feature_size, out_channels=out_channels
        )  # type: ignore

    def forward(self, x_in):
        hidden_states_out = self.swinViT(x_in, self.normalize)  # shape: (B, C, *spatial_size)
        enc0 = self.encoder1(x_in)
        enc1 = self.encoder2(hidden_states_out[0])
        enc2 = self.encoder3(hidden_states_out[1])
        enc3 = self.encoder4(hidden_states_out[2])
        dec4 = self.encoder10(hidden_states_out[4])
        dec3 = self.decoder5(dec4, hidden_states_out[3])
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        out = self.decoder1(dec0, enc0)
        logits = self.out(out)
        return dec4, logits


class SwinTransformer(nn.Module):
    """
    Swin Transformer based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self,
        in_chans: int,
        embed_dim: int,
        window_size: Sequence[int],
        patch_size: Sequence[int],
        depths: Sequence[int],
        num_heads: Sequence[int],
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: Type[nn.LayerNorm] = nn.LayerNorm,  # type: ignore
        patch_norm: bool = False,
        use_checkpoint: bool = False,
        spatial_dims: int = 3,
    ) -> None:
        """
        Args:
            in_chans: dimension of input channels.
            embed_dim: number of linear projection output channels.
            window_size: local window size.
            patch_size: patch size.
            depths: number of layers in each stage.
            num_heads: number of attention heads.
            mlp_ratio: ratio of mlp hidden dim to embedding dim.
            qkv_bias: add a learnable bias to query, key, value.
            drop_rate: dropout rate.
            attn_drop_rate: attention dropout rate.
            drop_path_rate: stochastic depth rate.
            norm_layer: normalization layer.
            patch_norm: add normalization after patch embedding.
            use_checkpoint: use gradient checkpointing for reduced memory usage.
            spatial_dims: spatial dimension.
        """

        super().__init__()
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.window_size = window_size
        self.patch_size = patch_size
        self.patch_embed = PatchEmbed(
            patch_size=self.patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,  # type: ignore
            spatial_dims=spatial_dims,
        )
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers1 = nn.ModuleList()
        self.layers2 = nn.ModuleList()
        self.layers3 = nn.ModuleList()
        self.layers4 = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2**i_layer),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=self.window_size,
                drop_path=dpr[sum(depths[:i_layer]): sum(depths[: i_layer + 1])],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                norm_layer=norm_layer,
                downsample='original',
                use_checkpoint=use_checkpoint,
            )
            if i_layer == 0:
                self.layers1.append(layer)
            elif i_layer == 1:
                self.layers2.append(layer)
            elif i_layer == 2:
                self.layers3.append(layer)
            elif i_layer == 3:
                self.layers4.append(layer)
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))

    @staticmethod
    def proj_out(x, normalize=False):
        if normalize:
            x_shape = x.size()
            if len(x_shape) == 5:
                n, d, h, w, ch = x_shape
                x = functor.layer_norm(x, [ch])
                x = rearrange(x, "n d h w c -> n c d h w")
                # x = x.contiguous()
            elif len(x_shape) == 4:
                n, h, w, ch = x_shape
                x = functor.layer_norm(x, [ch])
                x = rearrange(x, "n h w c -> n c h w")
                # x = x.contiguous()
            else:
                raise NotImplementedError("Only support 2D/3D data")
        return x

    def forward(self, x: torch.Tensor, normalize=True):
        ndim = x.ndim
        x0 = self.patch_embed(x)
        x0 = self.pos_drop(x0)
        if ndim == 5:
            x0 = rearrange(x0, "n c d h w -> n d h w c")
        elif ndim == 4:
            x0 = rearrange(x0, "n c h w -> n h w c")
        else:
            raise NotImplementedError("Only support 2D/3D data")
        # x0 = x0.contiguous()

        x0_out = self.proj_out(x0, normalize)
        x1 = self.layers1[0](x0)
        x1_out = self.proj_out(x1, normalize)
        x2 = self.layers2[0](x1)
        x2_out = self.proj_out(x2, normalize)
        x3 = self.layers3[0](x2)
        x3_out = self.proj_out(x3, normalize)
        x4 = self.layers4[0](x3)
        x4_out = self.proj_out(x4, normalize)
        return [x0_out, x1_out, x2_out, x3_out, x4_out]


class BasicLayer(nn.Module):
    """
    Basic Swin Transformer layer in one stage based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: Sequence[int],
        drop_path: list,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        norm_layer: Type[nn.LayerNorm] = nn.LayerNorm,  # type: ignore
        downsample: Literal['original', 'conv'] = None,
        downsample_size: int = None,
        use_checkpoint: bool = False,
    ) -> None:
        """
        Args:
            dim: number of feature channels.
            depth: number of layers in each stage.
            num_heads: number of attention heads.
            window_size: local window size.
            drop_path: stochastic depth rate.
            mlp_ratio: ratio of mlp hidden dim to embedding dim.
            qkv_bias: add a learnable bias to query, key, value.
            drop: dropout rate.
            attn_drop: attention dropout rate.
            norm_layer: normalization layer.
            downsample: downsample layer at the end of the layer.
            use_checkpoint: use gradient checkpointing for reduced memory usage.
        """
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        super().__init__()
        self.window_size = window_size
        self.shift_size = tuple(i // 2 for i in window_size)
        self.no_shift = tuple(0 for _ in window_size)
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.Sequential(
            *[
                SwinTransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=self.window_size,
                    shift_size=self.no_shift if (i % 2 == 0) else self.shift_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    norm_layer=norm_layer,
                    use_checkpoint=use_checkpoint,
                )
                for i in range(depth)
            ]
        )
        match downsample:
            case "original":
                assert downsample_size is None
                self.downsample = PatchMerging(dim=dim, norm_layer=norm_layer, spatial_dims=len(self.window_size))
            case "conv":
                downsample_size = downsample_size or dim * 2
                self.downsample = ConvPatchMerging(
                    in_channels=dim,
                    out_channels=downsample_size,
                    spatial_dims=len(self.window_size),
                )
            case None:
                self.downsample = None
            case _:
                raise ValueError("Only support 'original' and 'conv' downsample")

    def forward(self, x):
        # Input shape: (n, *spatial_size, c)
        x = self.blocks(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class SwinTransformerBlock(nn.Module):
    """
    Swin Transformer block based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: Sequence[int],
        shift_size: Sequence[int],
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: str = "GELU",
        norm_layer: Type[nn.LayerNorm] = nn.LayerNorm,  # type: ignore
        use_checkpoint: bool = False,
    ) -> None:
        """
        Args:
            dim: number of feature channels.
            num_heads: number of attention heads.
            window_size: local window size.
            shift_size: window shift size.
            mlp_ratio: ratio of mlp hidden dim to embedding dim.
            qkv_bias: add a learnable bias to query, key, value.
            drop: dropout rate.
            attn_drop: attention dropout rate.
            drop_path: stochastic depth rate.
            act_layer: activation layer.
            norm_layer: normalization layer.
            use_checkpoint: use gradient checkpointing for reduced memory usage.
        """

        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.use_checkpoint = use_checkpoint
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim,
            window_size=self.window_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(hidden_size=dim, mlp_dim=mlp_hidden_dim, act=act_layer, dropout_rate=drop, dropout_mode="swin")

    def swin_multi_head_self_attention(self, x, window_size, shift_size, attn_mask, pads):
        x_shape = x.shape
        b, *spatial_dims, c = x_shape

        padded = any(x != 0 for x in pads)
        pads = (0, 0) + pads
        x = functor.pad(x, pads)
        *dims, _ = x.shape

        if any(i > 0 for i in shift_size):
            if len(x_shape) == 5:
                shifted_x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1], -shift_size[2]), dims=(1, 2, 3))
            else:
                shifted_x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1]), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, window_size)
        attn_windows = self.attn(x_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, *(window_size + (c,)))
        shifted_x = window_reverse(attn_windows, window_size, dims)

        if any(i > 0 for i in shift_size):
            if len(x_shape) == 5:
                x = torch.roll(shifted_x, shifts=(shift_size[0], shift_size[1], shift_size[2]), dims=(1, 2, 3))
            elif len(x_shape) == 4:
                x = torch.roll(shifted_x, shifts=(shift_size[0], shift_size[1]), dims=(1, 2))
        else:
            x = shifted_x

        x = self.strip_output(x, tuple(spatial_dims), padded)
        return x

    @classmethod
    def strip_output(cls, x, spatial_dims: tuple, padded):
        if not padded:
            return x
        slices = cls._compute_strip_output_slices(spatial_dims)
        return x[slices].contiguous()

    @staticmethod
    @lru_cache
    def _compute_strip_output_slices(spatial_dims: tuple):
        slices = [slice(None)]
        for d in spatial_dims:
            slices.append(slice(d))
        slices.append(slice(None))
        slices = tuple(slices)
        return slices

    def forward_part1(self, x):
        x_shape = x.size()
        assert len(x_shape) in (4, 5), f"Only 2D/3D input data are supported, got input data of shape {x_shape[1:-1]}"

        b, *spatial_dims, c = x_shape
        spatial_dims = tuple(spatial_dims)
        window_size, shift_size = get_window_size(spatial_dims, self.window_size, self.shift_size)
        attn_mask, pads = compute_mask(spatial_dims, window_size, shift_size, x.device)

        x = self.norm1(x)
        x = self.swin_multi_head_self_attention(x, window_size, shift_size, attn_mask, pads)
        return x

    def forward_part2(self, x):
        return self.mlp(self.norm2(x))

    def forward(self, x):
        # Input shape: (b, *spatial_dims, c)
        shortcut = x
        x = self.stage1(x)
        x = shortcut + self.drop_path(x)
        shortcut = x
        x = self.stage2(x)
        x = shortcut + self.drop_path(x)
        return x

    def stage1(self, x):
        if self.use_checkpoint:
            x = checkpoint.checkpoint(self.forward_part1, x, use_reentrant=False)
        else:
            x = self.forward_part1(x)
        return x

    def stage2(self, x):
        if self.use_checkpoint:
            x = checkpoint.checkpoint(self.forward_part2, x, use_reentrant=False)
        else:
            x = self.forward_part2(x)
        return x


class WindowAttention(nn.Module):
    """
    Window based multi-head self attention module with relative position bias based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: Sequence[int],
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        """
        Args:
            dim: number of feature channels.
            num_heads: number of attention heads.
            window_size: local window size.
            qkv_bias: add a learnable bias to query, key, value.
            attn_drop: attention dropout rate.
            proj_drop: dropout rate of output.
        """

        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        ndim = len(self.window_size)

        assert ndim in (2, 3), \
            f"Only 2D/3D windows are supported, got input window of shape {self.window_size}"

        # 逻辑上, 计算相对位置是, 将一个 window 展平, 然后计算任意两个点之间的相对位置. 如果 window size 为 7x7x7,
        # 那么, 就有 (2*7-1) * (2*7-1) * (2*7-1) 个可能的相对位置. 对每个可能的相对位置,
        # 都会有一个长度为 num_heads 的向量来表示相对位置编码.
        if ndim == 3:
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros(
                    (2 * self.window_size[0] - 1) * (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1),
                    num_heads,
                )
            )
        else:
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
            )

        relative_position_index = compute_linear_relative_position_index(self.window_size)  # shape: (K, K)
        self.register_buffer("relative_position_index", relative_position_index)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask):
        # shape of mask: (nw, n, n)
        b, n, c = x.shape  # noqa: the number of windows, number of pixels in a window, and the number of channels
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # shape: (b, num_heads, n, feat)

        # TODO: 使用 torch.nn.functional.scaled_dot_product_attention 替换下面的逻辑以提升性能.
        #   -- 替换开始位置 --
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)  # (b, num_heads, n, n)
        relative_position_bias = (
            self.relative_position_bias_table[self.relative_position_index[:n, :n].reshape(-1)]
            .reshape(n, n, -1))  # (n, n, num_heads)
        relative_position_bias = relative_position_bias.permute(2, 0, 1)  # (num_heads, n, n)
        attn = attn + relative_position_bias.unsqueeze(0)
        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        #   -- 替换结束位置 --
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class PatchMerging(nn.Module):
    """
    Patch merging layer based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self, dim: int, norm_layer=nn.LayerNorm, spatial_dims: int = 3, allow_pad=True,
    ) -> None:  # type: ignore
        """
        Args:
            dim: number of feature channels.
            norm_layer: normalization layer.
            spatial_dims: number of spatial dims.
        """

        super().__init__()
        self.dim = dim
        self.allow_pad = allow_pad
        if spatial_dims == 3:
            self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)
            self.norm = norm_layer(8 * dim)
        elif spatial_dims == 2:
            self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
            self.norm = norm_layer(4 * dim)

    def forward(self, x):
        # 其实就是一个卷积操作: https://github.com/microsoft/Swin-Transformer/issues/256
        x_shape = x.size()
        if len(x_shape) == 5:
            b, d, h, w, c = x_shape
            pad_input = (h % 2 == 1) or (w % 2 == 1) or (d % 2 == 1)
            if pad_input:
                if self.allow_pad:
                    x = functor.pad(x, (0, 0, 0, w % 2, 0, h % 2, 0, d % 2))
                else:
                    raise ValueError(f"cannot merging tensor with spatial shape: {(d, h, w)} without padding.")
            x0 = x[:, 0::2, 0::2, 0::2, :]
            x1 = x[:, 1::2, 0::2, 0::2, :]
            x2 = x[:, 0::2, 1::2, 0::2, :]
            x3 = x[:, 0::2, 0::2, 1::2, :]
            x4 = x[:, 1::2, 0::2, 1::2, :]
            x5 = x[:, 0::2, 1::2, 0::2, :]
            x6 = x[:, 0::2, 0::2, 1::2, :]
            x7 = x[:, 1::2, 1::2, 1::2, :]
            x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], -1)

        elif len(x_shape) == 4:
            b, h, w, c = x_shape
            pad_input = (h % 2 == 1) or (w % 2 == 1)
            if pad_input:
                if self.allow_pad:
                    x = functor.pad(x, (0, 0, 0, w % 2, 0, h % 2))
                else:
                    raise ValueError(f"cannot merging tensor with spatial shape: {(h, w)} without padding.")
            x0 = x[:, 0::2, 0::2, :]
            x1 = x[:, 1::2, 0::2, :]
            x2 = x[:, 0::2, 1::2, :]
            x3 = x[:, 1::2, 1::2, :]
            x = torch.cat([x0, x1, x2, x3], -1)

        x = self.norm(x)
        x = self.reduction(x)
        return x


class ConvPatchMerging(nn.Module):
    def __init__(self, in_channels, out_channels, spatial_dims: int = 2, allow_pad: bool = False):
        super().__init__()
        self.allow_pad = allow_pad
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.spatial_dims = spatial_dims
        self.norm = nn.LayerNorm(in_channels * (2 ** spatial_dims))
        self.reduction = nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2, bias=False)

        if spatial_dims not in (2, 3):
            raise ValueError(f"Only 2D/3D windows are supported, got {spatial_dims}")
        if spatial_dims == 3:
            raise NotImplementedError("3D convolution is not supported yet.")

    def forward(self, x):
        # Input shape: (B, *spatial_size, C)
        b, h, w, c = x.size()
        # noinspection DuplicatedCode
        pad_input = (h % 2 == 1) or (w % 2 == 1)
        if pad_input:
            if self.allow_pad:
                x = functor.pad(x, (0, 0, 0, w % 2, 0, h % 2))
            else:
                raise ValueError(f"cannot merging tensor with spatial shape: {(h, w)} without padding.")
        x = rearrange(x, "b (h h2) (w w2) c -> b h w (h2 w2 c)", h2=2, w2=2)
        x = self.norm(x)
        x = rearrange(x, "b h w (h2 w2 c) -> b c (h h2) (w w2)", h2=2, w2=2)
        x = self.reduction(x)
        x = rearrange(x, "b c (h h2) (w w2) -> b (h h2) (w w2) c", h2=2, w2=2)
        return x


def window_partition(x: torch.Tensor, window_size):
    """window partition operation based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer

     Args:
        x: input tensor.
        window_size: local window size.
    """
    x_shape = x.size()
    assert len(x_shape) in (5, 4), f"Only 2D/3D windows are supported, got {x_shape[1:-1]}"

    if len(x_shape) == 5:
        b, d, h, w, c = x_shape
        x = x.view(
            b,
            d // window_size[0],
            window_size[0],
            h // window_size[1],
            window_size[1],
            w // window_size[2],
            window_size[2],
            c,
        )
        windows = (
            x.permute(0, 1, 3, 5, 2, 4, 6, 7)
            .contiguous()
            .view(-1, window_size[0] * window_size[1] * window_size[2], c)
        )
    else:
        b, h, w, c = x.shape
        x = x.view(b, h // window_size[0], window_size[0], w // window_size[1], window_size[1], c)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size[0] * window_size[1], c)
    return windows


def window_reverse(windows, window_size, dims):
    """window reverse operation based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer

     Args:
        windows: windows tensor. shape: (windows, pixels, channels)
        window_size: local window size.
        dims: dimension values.
    """

    assert len(dims) in (3, 4), f"Only 2D/3D windows are supported, got {dims[1:]}"
    if len(dims) == 4:
        b, d, h, w = dims
        x = windows.view(
            b,
            d // window_size[0],
            h // window_size[1],
            w // window_size[2],
            window_size[0],
            window_size[1],
            window_size[2],
            -1,
        )
        x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(b, d, h, w, -1)
    else:
        b, h, w = dims
        x = windows.view(b, h // window_size[0], w // window_size[1], window_size[0], window_size[1], -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
    return x


def get_window_size(x_size, window_size, shift_size=None) -> tuple[tuple, tuple]:
    """Computing window size based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer

     Args:
        x_size: input size.
        window_size: local window size.
        shift_size: window shifting size.
    """

    use_window_size = list(window_size)
    use_shift_size = None
    if shift_size is not None:
        use_shift_size = list(shift_size)
    for i in range(len(x_size)):
        if x_size[i] <= window_size[i]:
            use_window_size[i] = x_size[i]
            if shift_size is not None:
                use_shift_size[i] = 0

    if shift_size is None:
        return tuple(use_window_size), ensure_tuple_rep(0, len(window_size))
    else:
        return tuple(use_window_size), tuple(use_shift_size)


@lru_cache
def compute_mask(dims: tuple, window_size: tuple, shift_size: tuple, device):
    """Computing region masks based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer

     Args:
        dims: dimension values.
        window_size: local window size.
        shift_size: shift size.
        device: device.
    """

    cnt = 0
    ndims = len(dims)
    assert ndims == 2 or ndims == 3, f"Only support computing 2D/3D masks, but call to compute a {ndims}D mask. "

    if ndims == 3:
        d, h, w = dims
        dp = int(np.ceil(d / window_size[0])) * window_size[0]
        hp = int(np.ceil(h / window_size[1])) * window_size[1]
        wp = int(np.ceil(w / window_size[2])) * window_size[2]
        pads = [dp - d, hp - h, wp - w]
        d, h, w = dp, hp, wp
        # 构造一个 batch_size=1, channel数目=1 的图像作为mask. 按照这样的规则对图像的像素进行赋值:
        #  1. 在每个 window 内, 需要相互计算 attention 的一组像素, 赋予相同的整数值.
        #  2. 不同 attention 组的像素赋予不同的整数值.
        #  3. 注意不同 window 中的像素, 虽然肯定不属于相同的 attention 组, 但是仍然可以被赋予相同的整数值, 这是无关紧要的.
        img_mask = torch.zeros((1, d, h, w, 1), device='cpu')
        slices = create_window_slices(window_size, shift_size, pads)
        for d in slices[0]:
            for h in slices[1]:
                for w in slices[2]:
                    img_mask[:, d, h, w, :] = cnt
                    cnt += 1
    else:
        h, w = dims
        hp = int(np.ceil(h / window_size[0])) * window_size[0]
        wp = int(np.ceil(w / window_size[1])) * window_size[1]
        pads = [hp - h, wp - w]
        h, w = hp, wp
        img_mask = torch.zeros((1, h, w, 1), device='cpu')
        slices = create_window_slices(window_size, shift_size, pads)
        for h in slices[0]:
            for w in slices[1]:
                img_mask[:, h, w, :] = cnt
                cnt += 1

    img_mask = img_mask.to(device)
    # noinspection PyTypeChecker
    mask_windows = window_partition(img_mask, window_size)
    mask_windows = mask_windows.squeeze(-1)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))  # noqa

    pads = tuple(item for row in ((0, p) for p in reversed(pads)) for item in row)
    # print(f"dims: {dims}, window_size: {window_size}, shift_size: {shift_size} -> pads: {pads}")
    return attn_mask, pads


def compute_linear_relative_position_index(window_size):
    mesh_args = torch.meshgrid.__kwdefaults__
    ndim = len(window_size)

    # 逻辑上, 计算相对位置是, 将一个 window 展平, 然后计算任意两个点之间的相对位置. 如果 window size 为 7x7x7,
    # 那么, 就有 (2*7-1) * (2*7-1) * (2*7-1) 个可能的相对位置. 对每个可能的相对位置,
    # 都会有一个长度为 num_heads 的向量来表示相对位置编码.
    # 为了对 window 中任意两个点计算相对位置编码, 需要预先计算一个索引向量 (relative_position_index)
    if ndim == 3:
        coords_d = torch.arange(window_size[0])
        coords_h = torch.arange(window_size[1])
        coords_w = torch.arange(window_size[2])
        if mesh_args is not None:
            coords = torch.stack(torch.meshgrid(coords_d, coords_h, coords_w, indexing="ij"))  # shape: (3, 7, 7, 7)
        else:
            coords = torch.stack(torch.meshgrid(coords_d, coords_h, coords_w))
        coords_flatten = torch.flatten(coords, 1)  # shape: (3, K=7x7x7)  # noqa

        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 计算两两坐标之差(相对位置坐标)
        # shape of relative_coords: (K, K, 3), 其 (i, j) 元为 window 中第 i 个点与第 j 个点之间的相对位置 (长度为 3 的向量).
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # 将相对坐标值这一维移到最后

        # 将相对位置坐标进行平移, 使得每个相对位置都为正数
        relative_coords[:, :, 0] += window_size[0] - 1
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 2] += window_size[2] - 1

        # 与后面的代码一起, 实现坐标的线性化
        # 第 0 维每递进 1, 在线性化的坐标中, 应该递进 (2*window_size[2] - 1) * (2* window_size[1] - 1)
        relative_coords[:, :, 0] *= (2 * window_size[1] - 1) * (2 * window_size[2] - 1)
        # 第 1 维每递进 1, 在线性化的坐标中, 应该递进 2*window_size[2] - 1
        relative_coords[:, :, 1] *= 2 * window_size[2] - 1
    elif ndim == 2:
        coords_h = torch.arange(window_size[0])
        coords_w = torch.arange(window_size[1])
        if mesh_args is not None:
            coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        else:
            coords = torch.stack(torch.meshgrid(coords_h, coords_w))
        coords_flatten = torch.flatten(coords, 1)  # noqa
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size[0] - 1
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * window_size[1] - 1
    else:
        raise NotImplementedError("computing linear relative position index for 2D/3D windows are supported currently")

    relative_position_index = relative_coords.sum(-1)  # 坐标的线性化: shape: (K, K)
    return relative_position_index


def create_window_slices(window_sizes, shift_sizes, pads):
    def create_slice(window, shift, pad):
        if shift > 0:
            return (
                slice(-window),
                slice(-window, -(shift + pad)),
                slice(-(shift + pad), -shift),
                slice(-shift, None),
            )
        else:
            if pad == 0:
                return (slice(None),)
            else:
                return (
                    slice(-window),
                    slice(-window, -pad),
                    slice(-pad, None)
                )

    return [create_slice(window, shift, pad) for window, shift, pad in zip(window_sizes, shift_sizes, pads)]
