# -*- coding: utf-8 -*-
import math
import numpy as np
import torch
from torch import nn

from frbd.data.ds import DynSpectrum
from frbd.utils import linear_norm

# noinspection DuplicatedCode
class Normalizer:
    def __init__(self, vmin_threshold=0.2, vmax_threshold=0.95, norm_along_time_first=True,
                 normalize_bg: bool = False, check: bool = True):
        self.vmin_threshold = vmin_threshold
        self.vmax_threshold = vmax_threshold
        self.norm_time_dir_first = norm_along_time_first
        self.normalize_bg = normalize_bg
        self.check = check

    def __call__(self, img: np.ndarray | DynSpectrum) -> np.ndarray | DynSpectrum:
        if isinstance(img, DynSpectrum):
            img_ = img.data.astype(np.float32, copy=False)
            img_: "np.ndarray" = self(img_)
            return DynSpectrum(
                img_, img.times, img.freqs,
                time_index_strategy=img.time_index_strategy,
                freq_index_strategy=img.freq_index_strategy,
                observed_time=img.observed_time,
                observed_location=img.observed_loc,
                check=False,
            )

        if self.check:
            assert isinstance(img, np.ndarray), (
                f"input must be one of np.ndarray, DynSpectrum, or SimulatedFrb, or NormalizedSimulatedFrb, "
                f"but got a {type(img)} object. Note for some unknown reasons, in " "Jupyter notebook, "
                "the type of the input may be corrupted. Restart the jupyter kernel could resolve this issue."
            )

        if not np.issubdtype(img.dtype, np.floating):
            img = img.astype(np.float32, copy=False)

        if self.norm_time_dir_first:
            img = img - np.mean(img, axis=0, keepdims=True)
            img = linear_norm(img)
        else:
            img: "np.ndarray" = linear_norm(img)
            img -= np.mean(img, axis=0, keepdims=True)
            img = linear_norm(img)

        flat = img.flatten()  # 必须使用 flatten 而非 ravel, 因为下面的 partition 会改变原数组
        vmin_ind = int(np.floor(self.vmin_threshold * len(flat)))
        vmax_ind = int(np.floor(self.vmax_threshold * len(flat)))
        flat.partition(kth=[vmin_ind, vmax_ind])
        vmin, vmax = flat[vmin_ind], flat[vmax_ind]
        img = np.clip(img, vmin, vmax)
        img = linear_norm(img)
        return img


class Downsampler:
    def __init__(self, factor: int | tuple[int, int] = 2):
        if isinstance(factor, int):
            self.factor = (factor, factor)
        else:
            self.factor = factor

    def __call__(self, x: DynSpectrum) -> DynSpectrum:
        shape = x.shape
        array = x.data
        time_steps = int(math.floor(shape[0] / self.factor[0]))
        freq_steps = int(math.floor(shape[1] / self.factor[1]))

        padded_freq = shape[1] - freq_steps * self.factor[1]
        padded_left = padded_freq // 2
        padded_right = padded_freq - padded_left

        array = array[:time_steps * self.factor[0], padded_left:shape[1]-padded_right]
        array = np.reshape(array, (time_steps, self.factor[0], freq_steps, self.factor[1]))
        # 对于 MaskedArray, 即使设置的 dtype 为 np.float32, 运行时仍然会被转换成 np.float64, 不知道为什么.
        array = np.mean(array, axis=(1, 3), dtype=np.float32).astype(np.float32)

        start_time = np.mean(x.times[:self.factor[0]])
        time_step = self.factor[0] * x.time_step
        times = start_time + np.arange(time_steps) * time_step

        freqs = x.freqs[padded_left:shape[1]-padded_right]
        freqs = np.reshape(freqs, (freq_steps, self.factor[1]))
        freqs = np.mean(freqs, axis=1)

        return DynSpectrum(
            array, times, freqs,
            time_index_strategy=x.time_index_strategy,
            freq_index_strategy=x.freq_index_strategy,
            observed_time=x.observed_time,
            observed_location=x.observed_loc,
            check=True,
        )


class RelativePositionTableBuilder(nn.Module):
    def __init__(
            self, max_crop_len: int = 125, head_len: int = 3, max_freq_segments: int = 32, max_time_segments: int = 120,
            with_absolute_position: bool = False, freq_first: bool = True,
    ):
        super().__init__()

        self.head_len = head_len
        self.prefix_len = max_freq_segments
        self.max_freq_segments = max_freq_segments
        self.max_time_segments = max_time_segments
        self.max_crop_len = max_crop_len
        self.with_absolute_position = with_absolute_position
        self.freq_first = freq_first

        # 分块计算相对位置矩阵.
        # 每个分块的含义见: https://y0xln57t5wi.feishu.cn/wiki/DqeGwZICDiX3ZAk6cbwcKESunHr?fromScene=spaceOverview
        position_mat_size = self.head_len + self.prefix_len + self.max_crop_len
        positions = torch.zeros((position_mat_size, position_mat_size), dtype=torch.int64)

        # ①
        num_positions = self.head_len * self.head_len
        positions[:self.head_len, :self.head_len] = torch.arange(num_positions).reshape(self.head_len, self.head_len)
        offset = num_positions

        # ②
        num_positions = self.prefix_len * self.head_len
        positions[:self.head_len, self.head_len:(self.head_len + self.prefix_len)] = (
            torch.arange(offset, offset + num_positions).reshape(self.head_len, self.prefix_len))
        offset += num_positions

        # ③
        num_positions = self.prefix_len * self.head_len
        positions[self.head_len:(self.head_len + self.prefix_len), :self.head_len] = (
            torch.arange(offset, offset + num_positions).reshape(self.prefix_len, self.head_len))
        offset += num_positions

        # ⑥
        num_positions = 2 * self.prefix_len - 1
        relative_table = self.compute_linear_relative_position_table(self.prefix_len)
        positions[self.head_len:(self.head_len + self.prefix_len), self.head_len:(self.head_len + self.prefix_len)] = (
                relative_table + offset)
        offset += num_positions

        base_positions = positions
        self.base_offset = offset

        # 余下的分块需要在拿到具体的输入实例后, 才能计算. 但可以为每个分块创建一个相对位置的索引表.
        # ④
        num_positions = self.prefix_len * self.head_len
        position_index4 = torch.arange(offset, offset + num_positions).reshape(self.head_len, self.max_freq_segments)
        offset += num_positions

        # ⑤
        num_positions = self.prefix_len * self.head_len
        position_index5 = torch.arange(offset, offset + num_positions).reshape(self.max_freq_segments, self.head_len)
        offset += num_positions

        # ⑦
        num_positions = 2 * self.prefix_len - 1
        position_index7 = relative_table + offset
        offset += num_positions

        # ⑧
        num_positions = 2 * self.prefix_len - 1
        position_index8 = relative_table + offset
        offset += num_positions

        # ⑨
        num_positions = (2 * self.max_freq_segments - 1) * (2 * self.max_time_segments - 1)
        position_index9 = (self.compute_linear_relative_position_table((self.max_freq_segments, self.max_time_segments))
                           + offset)
        self.base_offset9 = offset

        offset += num_positions
        total_num_positions = offset

        self.register_buffer("base_positions", base_positions)
        self.register_buffer("position_index4", position_index4)
        self.register_buffer("position_index5", position_index5)
        self.register_buffer("position_index7", position_index7)
        self.register_buffer("position_index8", position_index8)
        self.register_buffer("position_index9", position_index9)

        assert total_num_positions == (
                self.head_len * self.head_len +
                4 * head_len * self.prefix_len +
                3 * (2 * self.prefix_len - 1) +
                (2 * max_freq_segments - 1) * (2 * max_time_segments - 1)
        )
        _all_positions = set(self.base_positions.flatten().tolist())
        _all_positions.update(
            self.position_index4.flatten().tolist(),
            self.position_index5.flatten().tolist(),
            self.position_index7.flatten().tolist(),
            self.position_index8.flatten().tolist(),
            self.position_index9.flatten().tolist(),
        )
        assert np.all(np.equal(np.diff(np.array(sorted(_all_positions))), 1))  # noqa
        assert len(_all_positions) == total_num_positions, \
            f"Got {len(_all_positions)} distinct positions, but expecting {total_num_positions}"

    def forward(self, coords: tuple[torch.Tensor, ...]):
        if len(coords) == 2:
            return self.build(coords)
        elif len(coords) == 3:
            return self.build_batch(coords)
        else:
            raise ValueError(f"Got {len(coords)} coordinates, but expecting 2 or 3")

    def build(self, coords):
        positions = self.base_positions.clone()
        if self.freq_first:
            freq_coord, time_coord = coords
        else:
            time_coord, freq_coord = coords

        i1 = torch.arange(self.head_len)
        i2 = torch.tensor(freq_coord)
        # ④
        positions[:self.head_len, self.head_len + self.prefix_len:] = self.position_index4[
            i1.unsqueeze(1),
            i2.unsqueeze(0)
        ]

        # ⑤
        positions[self.head_len + self.prefix_len:, :self.head_len] = self.position_index5[
            i2.unsqueeze(1),
            i1.unsqueeze(0),
        ]

        # ⑦
        i_offset1 = self.head_len
        i_offset2 = self.head_len + self.prefix_len
        j_offset = self.head_len + self.prefix_len
        i1 = torch.arange(self.prefix_len)
        positions[i_offset1:i_offset2, j_offset:] = self.position_index7[
            i1.unsqueeze(1),
            i2.unsqueeze(0),
        ]

        # ⑧
        i_offset = self.head_len + self.prefix_len
        j_offset1 = self.head_len
        j_offset2 = self.head_len + self.prefix_len
        positions[i_offset:, j_offset1:j_offset2] = self.position_index8[
            i2.unsqueeze(1),
            i1.unsqueeze(0),
        ]

        # ⑨
        i_offset = self.head_len + self.prefix_len
        j_offset = self.head_len + self.prefix_len
        i1 = torch.tensor(time_coord)
        index = self.max_time_segments * i2 + i1
        positions[i_offset:, j_offset:] = self.position_index9[
            index.unsqueeze(1),
            index.unsqueeze(0),
        ]

        if self.with_absolute_position:
            clip_abs_pos = torch.tensor(freq_coord, dtype=torch.long)  # (L, )
            return clip_abs_pos, positions

        return positions

    def build_batch(self, coords):
        if self.freq_first:
            batch_coord, freq_coord, time_coord = coords  # (B, L), (B, L), (B, L)
        else:
            batch_coord, time_coord, freq_coord = coords  # (B, L), (B, L), (B, L)

        batch_size = batch_coord.shape[0]

        positions = self.base_positions.clone()  # (N := H+P+L, N)
        positions = positions.repeat(batch_size, 1, 1)  # (B, N, N)

        i1 = torch.arange(self.head_len)
        i2 = freq_coord

        # ④
        positions[:, :self.head_len, self.head_len + self.prefix_len:] = self.position_index4[
            i1.reshape(1, self.head_len, 1),  # (B, H, 1)
            i2.reshape(batch_size, 1, -1)     # (B, 1, L)
        ]  # (B, H, L)

        # ⑤
        positions[:, self.head_len + self.prefix_len:, :self.head_len] = self.position_index5[
            i2.reshape(batch_size, -1, 1),    # (B, L, 1)
            i1.reshape(1, 1, self.head_len),  # (B, 1, H)
        ]  # (B, L, H)

        # ⑦
        i_offset1 = self.head_len
        i_offset2 = self.head_len + self.prefix_len
        j_offset = self.head_len + self.prefix_len
        i1 = torch.arange(self.prefix_len)
        positions[:, i_offset1:i_offset2, j_offset:] = self.position_index7[
            i1.reshape(1, -1, 1),   # (B, P, 1)
            i2.reshape(batch_size, 1, -1),  # (B, 1, L)
        ]  # (B, P, L)

        # ⑧
        i_offset = self.head_len + self.prefix_len
        j_offset1 = self.head_len
        j_offset2 = self.head_len + self.prefix_len
        positions[:, i_offset:, j_offset1:j_offset2] = self.position_index8[
            i2.reshape(batch_size, -1, 1),   # (B, L, 1)
            i1.reshape(1, 1, -1)             # (B, 1, P)
        ]  # (B, L, P)

        # ⑨
        i_offset = self.head_len + self.prefix_len
        j_offset = self.head_len + self.prefix_len
        index = self.max_time_segments * freq_coord + time_coord  # (B, L)
        positions[:, i_offset:, j_offset:] = self.position_index9[
            index.unsqueeze(2),
            index.unsqueeze(1),
        ]  # (B, L, L)

        if self.with_absolute_position:
            clip_abs_pos = torch.tensor(freq_coord, dtype=torch.long)  # (B, L)
            return clip_abs_pos, positions

        return positions

    # @staticmethod
    # def compute_linear_relative_position_1d(max_seq_len: int, x: Tensor, y: Optional[Tensor] = None,
    #                                         offset: Optional[int] = None):
    #     if y is None:
    #         y = x
    #     relative_coords = x[:, None] - y[None, :]  # (L, 1) - (1, L) -> (L, L)
    #     relative_coords[...] += max_seq_len - 1  # Makes sure the first dim is non-negative
    #
    #     if offset:
    #         return relative_coords + offset
    #     else:
    #         return relative_coords

    @staticmethod
    def compute_linear_relative_position_2d(max_dim_len, pos: torch.Tensor):
        # shape of pos: (*, L, 2), where L is the length of the sequence. pos[i] is the coordinate of the i-th token.
        relative_coords = pos[..., :, None, :] - pos[..., None, :, :]  # (*, L, 1, 2) - (*, 1, L, 2) -> (*, L, L, 2)
        relative_coords[..., 0] += max_dim_len[0] - 1  # Makes sure the first dim is non-negative
        relative_coords[..., 1] += max_dim_len[1] - 1  # Makes sure the second dim is non-negative

        # Offset the first dim. to make each index unique after linearization
        relative_coords[..., 0] *= 2 * max_dim_len[1] - 1
        relative_position = relative_coords.sum(-1)  # 坐标的线性化: shape: (*, L, L)
        return relative_position

    @classmethod
    def compute_linear_relative_position_table(cls, max_dim_len: tuple | int):
        # 下面展示一维的情况：
        #    q\k  | 0  1  2 |
        #     0   | 0 -1 -2 |         | 2  1  0 |
        #     1   | 1  0 -1 |  +2 =>  | 3  2  1 |
        #     2   | 2  1  0 |         | 4  3  2 |
        # 因此, 可以看做 0 代表相对位置为 -3, 1 代表相对位置为 -1,  2 代表 相对位置为 0.

        mesh_args = torch.meshgrid.__kwdefaults__

        if isinstance(max_dim_len, int):
            max_dim_len = (max_dim_len,)
        ndim = len(max_dim_len)

        with torch.no_grad():
            if ndim == 1:
                max_dim_len = max_dim_len[0]
                q_indexes = torch.arange(max_dim_len)
                k_indexes = torch.arange(max_dim_len)
                rel_pos = q_indexes.unsqueeze(1) - k_indexes.unsqueeze(0)
                return rel_pos + (max_dim_len - 1)  # shape: (n, n)
            elif ndim == 2:
                coords_h = torch.arange(max_dim_len[0])
                coords_w = torch.arange(max_dim_len[1])
                if mesh_args is not None:
                    coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)
                else:
                    coords = torch.stack(torch.meshgrid(coords_h, coords_w), dim=-1)  # (h, w, 2)
                coords_flatten = torch.flatten(coords, 0, 1)  # (h * w, 2)
                return cls.compute_linear_relative_position_2d(max_dim_len, coords_flatten)
            else:
                raise NotImplementedError('relative position index computing is not support for ndim > 2')
