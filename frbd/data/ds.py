# -*- coding: utf-8 -*-
import os
import math
import base64
import numbers
import warnings
import numpy as np
from numpy import ma
import polars as pl
from io import BytesIO
from astropy.io import fits
from scipy.stats import mstats
import matplotlib.pyplot as plt
from num2tex import num2tex
from scipy import stats
from dataclasses import dataclass
from contextlib import contextmanager
from dataclasses_json import dataclass_json
from sigpyproc.readers import FilReader
from typing import Literal, Optional, Self, Tuple, Union, Collection, Dict, Callable, Any

from frbd.theory import kdm, merge_polarization, arrive_times
from frbd.utils import import_class
from frbd.config import rcParams
from frbd.utils import overrides, linear_norm


@dataclass(frozen=True)
class PhysicalParam:
    value: float
    err: float | None = None

    def repr_latex(self, format_spec: str = None):
        if self.err is not None:
            return fr"{num2tex(self.value).__format__(format_spec)} \pm {num2tex(self.err).__format__(format_spec)}"
        else:
            return fr"{num2tex(self.value).__format__(format_spec)}"

    def __str__(self):
        if self.err is not None:
            return f"{self.value} ± {self.err}"
        else:
            return f"{self.value}"

    def __format__(self, format_spec):
        if self.err is not None:
            return f"{self.value.__format__(format_spec)} ± {self.err.__format__(format_spec)}"
        else:
            return f"{self.value.__format__(format_spec)}"


@dataclass_json
@dataclass(frozen=True, kw_only=True)
class ObservedTime:
    stt_imjd: Optional[int] = None
    stt_smjd: Optional[int] = None
    stt_offs: Optional[float] = None
    mjd: Optional[float] = None

    def __post_init__(self):
        if self.mjd is not None:
            assert self.stt_imjd is None and self.stt_smjd is None and self.stt_offs is None
            stt_imjd, stt_smjd, stt_offs = self.to_parts()
            object.__setattr__(self, "stt_imjd", stt_imjd)
            object.__setattr__(self, "stt_smjd", stt_smjd)
            object.__setattr__(self, "stt_offs", stt_offs)
        else:
            assert self.stt_imjd is not None and self.stt_smjd is not None and self.stt_offs is not None
            object.__setattr__(self, "mjd", self.to_mjd())

    def to_mjd(self):
        if self.mjd is None:
            return self.stt_imjd + (self.stt_smjd + self.stt_offs) / 86400.0
        else:
            return self.mjd

    def to_parts(self):
        if self.mjd is not None:
            stt_imjd, d = divmod(self.mjd, 1)
            d *= 86400.0
            stt_smjd, stt_offs = divmod(d, 1)
            return int(stt_imjd), int(stt_smjd), stt_offs
        else:
            return self.stt_imjd, self.stt_smjd, self.stt_offs


@dataclass(frozen=True)
class ObservedLocation:
    ra: str
    dec: str


class DynSpectrum:
    def __init__(
            self,
            data: np.ndarray,
            times: np.ndarray,
            frequencies: np.ndarray,
            time_index_strategy: Literal['both', 'left', 'right', 'none'] = 'both',
            freq_index_strategy: Literal['both', 'left', 'right', 'none'] = 'both',
            check: bool = True,
            indexer_dtype: str | np.dtype = np.float64,
            observed_time: ObservedTime = None,
            observed_location: ObservedLocation = None,
            time_block_size: int = None,
    ) -> None:
        if check:
            self.check_args(data, times, frequencies)
        self.data = data
        self.times = times.ravel().astype(indexer_dtype, copy=False)
        self.freqs = frequencies.ravel().astype(indexer_dtype, copy=False)
        self.freq_indexer = pl.DataFrame({"freq": self.freqs}).with_row_index().set_sorted('freq')
        self.time_indexer = pl.DataFrame({"time": self.times}).with_row_index().set_sorted('time')
        self.time_index_strategy = time_index_strategy
        self.freq_index_strategy = freq_index_strategy
        self.time_block_size = time_block_size or data.shape[0]

        self.num_time_steps = self.times.size
        self.num_freq_steps = self.freqs.size

        if self.times.size > 0:
            self.start_time = self.times[0]
            self.end_time = self.times[-1]
        else:
            self.start_time = None
            self.end_time = None

        if self.freqs.size > 0:
            self.min_freq = self.freqs[0]
            self.max_freq = self.freqs[-1]
        else:
            self.min_freq = None
            self.max_freq = None

        if self.num_time_steps >= 2:
            self.time_step = self.times[1] - self.times[0]
        else:
            self.time_step = np.nan

        if self.num_freq_steps >= 2:
            self.freq_step = self.freqs[1] - self.freqs[0]
        else:
            self.freq_step = np.nan

        self.observed_time = observed_time
        self.observed_loc = observed_location
        self.nbits = self.data.dtype.itemsize * 8
        assert self.nbits in [8, 32], f"got {self.nbits} bits data"

    def with_attribs(self, other: Self) -> Self:
        self.time_index_strategy = other.time_index_strategy
        self.freq_index_strategy = other.freq_index_strategy
        self.observed_time = other.observed_time
        self.observed_loc = other.observed_loc
        self.time_block_size = other.time_block_size
        return self

    @property
    def shape(self):
        return self.data.shape

    def __getitem__(self, index):
        time_index, freq_index = self.parse_index(index)
        data = self.data[time_index, freq_index]
        times = self.times[time_index]
        freqs = self.freqs[freq_index]
        return self.__class__(
            data, times, freqs, self.time_index_strategy, self.freq_index_strategy,
            check=False, observed_time=self.observed_time, observed_location=self.observed_loc,
        )

    def parse_index(self, index):
        if not isinstance(index, (tuple, list)):
            index = (index, slice(None))
        index = tuple(map(lambda x: slice(None) if x is None else x, index))

        try:
            time_index, freq_index = index
        except ValueError as e:
            e.add_note(f"At most two indices (for time and frequency, respectively) "
                       f"can be used to be used to index a {self.__class__.__name__} object.")
            raise e

        freq_index = self._parse_index(freq_index, self.freq_indexer, "freq", self.freq_index_strategy)
        time_index = self._parse_index(time_index, self.time_indexer, "time", self.time_index_strategy)

        return time_index, freq_index

    def dedisperse(self, dm: float, ref_time: float, ref_freq: float):
        """
        De-disperse the spectrum.
        """

        if ref_time < self.start_time or ref_time > self.end_time:
            warnings.warn(
                f"Reference time {ref_time} is outside the observation time range {self.start_time} - {self.end_time}. "
                f"Can not De-disperse for such a reference time. ")
            return None

        if not np.isfinite(ref_freq) or ref_freq > self.max_freq or ref_freq < self.min_freq:
            warnings.warn(
                f"Reference time {ref_time} does not correspond to a valid frequency range "
                f"{self.min_freq} - {self.max_freq} MHz. ")
            return None

        delay_time = arrive_times(self.freqs, ref_time, ref_freq, dm) - ref_time
        delay_idxes = np.round(delay_time / self.time_step).astype(np.int64)

        data = self.data.copy()
        mask = np.ones(self.data.shape, dtype=np.bool_)

        for j in range(self.num_freq_steps):
            delay_idx = delay_idxes[j]

            if delay_idx > 0:
                if delay_idx < self.num_time_steps:
                    data[:self.num_time_steps - delay_idx, j] = data[delay_idx:, j]
                    data[self.num_time_steps - delay_idx:, j] = 0
                    mask[:self.num_time_steps - delay_idx, j] = False
            elif delay_idx < 0:
                if -delay_idx < self.num_time_steps:
                    data[-delay_idx:, j] = data[:self.num_time_steps + delay_idx, j]
                    data[:-delay_idx, j] = 0
                    mask[-delay_idx:, j] = False
            else:
                mask[:, j] = False

        data = ma.array(data, mask=mask, dtype=data.dtype)
        return DynSpectrum(data, self.times, self.freqs, check=False).with_attribs(self)

    def __add__(self, other):
        self.__check_shape_for_arithmetic_ops(other)

        if isinstance(other, (numbers.Number, np.ndarray)):
            data = self.data + other
        elif isinstance(other, self.__class__):
            data = self.data + other.data
        else:
            return NotImplemented

        return self.__class__(data, self.times, self.freqs,
                              self.time_index_strategy, self.freq_index_strategy, check=False)

    def __radd__(self, other):
        if isinstance(other, (numbers.Number, np.ndarray, self.__class__)):
            return self.__add__(other)
        else:
            return NotImplemented

    def __iadd__(self, other):
        self.__check_shape_for_arithmetic_ops(other)
        if isinstance(other, (numbers.Number, np.ndarray, self.__class__)):
            self.data += other
            return self
        else:
            return NotImplemented

    def __mul__(self, other):
        self.__check_shape_for_arithmetic_ops(other)

        if isinstance(other, (numbers.Number, np.ndarray)):
            data = self.data * other
        elif isinstance(other, self.__class__):
            data = self.data * other.data
        else:
            return NotImplemented
        return self.__class__(data, self.times, self.freqs,
                              self.time_index_strategy, self.freq_index_strategy, check=False)

    def __rmul__(self, other):
        if isinstance(other, (numbers.Number, np.ndarray, self.__class__)):
            return self.__mul__(other)
        else:
            return NotImplemented

    # noinspection DuplicatedCode
    def __imul__(self, other):
        self.__check_shape_for_arithmetic_ops(other)
        if isinstance(other, (numbers.Number, np.ndarray, self.__class__)):
            self.data *= other
            return self
        else:
            return NotImplemented

    def downsample(self, time_step_size, freq_step_size, *, strict: bool = False, copy: bool = True):
        if not copy and time_step_size == 1 and freq_step_size == 1:
            return self

        array = self.data
        shape = array.shape

        if strict:
            assert shape[0] % time_step_size == 0 and shape[1] % freq_step_size == 0

        time_steps = int(math.floor(shape[0] / time_step_size))
        freq_steps = int(math.floor(shape[1] / freq_step_size))

        padded_freq = shape[1] - freq_steps * freq_step_size
        padded_left = padded_freq // 2
        padded_right = padded_freq - padded_left

        array = array[:time_steps * time_step_size, padded_left:shape[1]-padded_right]
        array = np.reshape(array, (time_steps, time_step_size, freq_steps, freq_step_size))
        array = np.mean(array, axis=(1, 3)).astype(np.float32)

        times = np.reshape(self.times, (time_steps, time_step_size))
        times = np.mean(times, axis=1)

        freqs = self.freqs[padded_left:shape[1]-padded_right]
        freqs = np.reshape(freqs, (freq_steps, freq_step_size))
        freqs = np.mean(freqs, axis=1)

        r = self.__class__(array, times, freqs).with_attribs(self)
        if shape[0] % time_step_size != 0:
            r.time_block_size = None
        else:
            r.time_block_size = self.time_block_size // time_step_size if self.time_block_size is not None else None
        return r

    def to_float(self) -> Self:
        data = self.data.astype(np.float32, copy=False)
        return self.__class__(data, self.times, self.freqs).with_attribs(self)

    def to_uint8(self, copy: bool = False) -> Self:
        if self.data.dtype == np.uint8:
            if not copy:
                return self
            return self.__class__(self.data, self.times, self.freqs).with_attribs(self)
        min_v, max_v = self.data.min(), self.data.max()
        if np.allclose(min_v, max_v):
            data = np.zeros_like(self.data, dtype=np.uint8)
        else:
            data = (self.data - min_v) / ((max_v - min_v) / 255.0)
        data = data.astype(np.uint8)
        return self.__class__(data, self.times, self.freqs).with_attribs(self)

    def perturb(self, noise_scale: float, std_bg_rate: float):
        bg = self.to_float()
        beta = np.float32(noise_scale)
        alpha = np.sqrt(1.0 - beta ** 2, dtype=np.float32)
        stats_ = bg.calc_stats(
            types=['tstd'],
            transform=lambda x: mstats.trimtail(x, 1 - std_bg_rate, tail='right'))
        bg_std = stats_['tstd'] * beta
        if bg_std > 0:
            alpha = np.random.uniform(low=alpha, high=2.0 - alpha)  # 突破公式, 让变化更丰富.
            bg *= alpha
            noise = np.random.normal(scale=bg_std, size=bg.shape).astype(np.float32)
            bg += noise
        bg = bg.to_uint8()  # 保证加噪后的数据与原始数据数据在同一个域中，避免因为添加噪声生成的小数成为明显特征。
        return bg

    def chunk_along_time(
            self,
            time_size: float | int,
            overlap: float | int = 0,
            padding: bool = True
    ) -> "list[Self]":
        if isinstance(time_size, float):
            time_size = int(round(time_size / self.time_step))

        if isinstance(overlap, float):
            overlap = int(round(overlap * time_size))

        assert overlap < time_size and time_size > 0
        if time_size > self.num_time_steps:
            if padding:
                new_data = np.concat([
                    self.data,
                    np.zeros((time_size - self.num_time_steps, self.num_freq_steps), dtype=self.data.dtype)],
                    axis=0
                )
                times = np.arange(time_size, dtype=np.float64) * self.time_step + self.start_time
                return [self.__class__(new_data, times, self.freqs).with_attribs(self)]
            else:
                return [self]

        num_chunks = math.ceil(self.num_time_steps / time_size)
        base_length = self.num_time_steps // num_chunks
        overlap = max(time_size - base_length, overlap)

        result = [self[:time_size]]  # note that time_size <= self.num_time_steps, so this is fine.
        start = time_size
        while start < self.num_time_steps:
            i = start - overlap
            j = i + time_size
            if j < self.num_time_steps:
                result.append(self[i:j])
            else:
                result.append(self[-time_size:])
                break
            start = j
        return result

    def __check_shape_for_arithmetic_ops(self, other):
        if isinstance(other, self.__class__) and (
                self.num_time_steps != other.num_time_steps or
                self.num_freq_steps != other.num_freq_steps or
                self.time_step != other.time_step or self.freq_step != other.freq_step or
                self.start_time != other.start_time or self.end_time != other.end_time or
                self.min_freq != other.min_freq or self.max_freq != other.max_freq):
            raise ValueError(f"The two {self.__class__.__name__} objects should have the same time and "
                             f"frequency ranges and resolutions.")

    def get_cover_box(self, min_value: float = -math.inf, max_value: float = math.inf) -> Self:
        """给定像素的值范围，过滤出符合条件的像素, 并返回覆盖这些像素的最小矩形区域的动态谱.

        .. note::
           返回的动态谱中的值, 可能存在不在给定值范围内的像素. 该函数设计为处理动态谱的 mask 等数据, 而非观测的动态谱数据.

        :param min_value: 过滤像素使用的最小值
        :param max_value: 过滤像素使用的最大值
        :return: 覆盖给定值范围的所有像素的最小矩形区域限定的动态谱
        """

        if min_value == -math.inf and max_value == math.inf:
            return self

        mask = (self.data >= min_value) & (self.data <= max_value)
        freq_mask = np.any(mask, axis=0)
        freq_idxes = np.nonzero(freq_mask)[0]
        if len(freq_idxes) == 0:
            freq_index = slice(0, 0)
        else:
            freq_index = slice(freq_idxes[0], freq_idxes[-1] + 1)

        time_mask = np.any(mask, axis=1)
        time_idxes = np.nonzero(time_mask)[0]
        if len(time_idxes) == 0:
            time_index = slice(0, 0)
        else:
            time_index = slice(time_idxes[0], time_idxes[-1] + 1)

        return self[time_index, freq_index]

    def elapsed_time(self) -> float:
        if self.end_time is None or self.start_time is None:
            return 0.0
        else:
            return self.end_time - self.start_time

    def bandwidth(self) -> float:
        if self.max_freq is None or self.min_freq is None:
            return 0.0
        else:
            return self.max_freq - self.min_freq

    def fit_frb_params(
            self, ref_freq: float = None,
            sample_fit_points: int = None,
            min_signal_time_span: float = 0.02,
            min_signal_freq_span: float = 30.0,
            min_fit_points: int = 100,
    ) -> tuple[PhysicalParam, PhysicalParam, tuple] | None:
        """
        该函数用于从元素类型为 bool, 或者等价的类型的动态谱中抽取 DM, ToA 值等物理参数. 值为 0 的元素被认为是背景被忽略, 仅从非零值
        抽取信号位置, 使用线性回归估计 DM 值和 ToA 值.
        :param ref_freq: 用于计算 DM 值的频率. 未给定是, 使用当前动态谱最大的频率值.
        :param sample_fit_points: 进行拟合时, 采用的点数. 为给出时, 使用所有点.
        :param min_signal_time_span: 当时间跨度并且频率跨度都小于一个阈值时, 过滤掉该信号. 该值指定了时间跨度阈值.
        :param min_signal_freq_span: 当时间跨度并且频率跨度都小于一个阈值时, 过滤掉该信号. 该值指定了频率跨度阈值.
        :param min_fit_points: 当抽取到的数据点至少是该值时才进行拟合
        :return:  一个元组, 包含 DM 值和 ToA 值
        """
        if ref_freq is None:
            ref_freq = self.max_freq
        times = self.times
        freqs = self.freqs

        time_index, freq_index = np.nonzero(self.data)
        if len(time_index) >= max(min_fit_points, 2):
            times = times[time_index]
            freqs = freqs[freq_index]
        else:
            return None

        num_points = len(times)
        if times[-1] - times[0] < min_signal_time_span and freqs[-1] - freqs[0] < min_signal_freq_span:
            return None

        if sample_fit_points is None or sample_fit_points > num_points:
            sample_fit_points = num_points

        if 2 < sample_fit_points < num_points:
            # 推理代码最好保持可重复
            # draw_points = dm_fit_points - 2
            # draw_indexes = np.random.choice(num_points - 2, draw_points, replace=False)
            # draw_indexes = np.concatenate([np.array([0, len(times) - 1], dtype=draw_indexes.dtype), draw_indexes + 1])
            draw_indexes = np.linspace(0, num_points - 1, sample_fit_points, dtype=np.int32)
            times = times[draw_indexes]
            freqs = freqs[draw_indexes]
        elif sample_fit_points <= 2:
            t_low = times[-1]
            t_high = times[0]
            f_high = freqs[-1]
            f_low = freqs[0]
            tmp = (t_low - t_high) / (f_low ** -2 - f_high ** -2)
            dm = tmp / kdm
            t0 = t_low - tmp * (f_low ** (-2) - ref_freq ** (-2))
            return PhysicalParam(dm), PhysicalParam(t0), (
                    np.array([t_low, t_high], dtype=np.float64),
                    np.array([f_low, f_high], dtype=np.float64),
                )

        x = freqs ** (-2)
        y = times
        try:
            res = stats.linregress(x, y)
        except ValueError:
            return None

        dm = res.slope / kdm
        t0 = res.intercept + res.slope * ref_freq ** (-2)

        # tinv = lambda p, df: abs(stats.t.ppf(p/2, df))
        # ts = tinv(0.05, len(x)-2)
        ts = abs(stats.t.ppf(0.05 / 2, len(x) - 2))
        std_dm = ts * res.stderr / kdm
        std_t0 = ts * np.sqrt(res.intercept_stderr ** 2 + res.stderr ** 2 * ref_freq ** (-4))
        return PhysicalParam(dm, std_dm), PhysicalParam(t0, std_t0), (times, freqs)

    def describe(self):
        print(f"{self.__class__.__name__} object:")
        print(f"  - shape: {self.data.shape}")
        print(f"  - time ranges from {self.times[0]} to {self.times[-1]} by step {self.time_step} "
              f"({len(self.times)} steps in total)")
        print(f"  - frequency ranges from {self.freqs[0]} to {self.freqs[-1]} by step {self.freq_step} "
              f"({len(self.freqs)} steps in total)")

    @contextmanager
    def index_strategy(self,
                       time_index_strategy: Literal['both', 'left', 'right', 'none', None] = None,
                       freq_index_strategy: Literal['both', 'left', 'right', 'none', None] = None):
        tis = self.time_index_strategy
        fis = self.freq_index_strategy
        self.time_index_strategy = time_index_strategy or tis
        self.freq_index_strategy = freq_index_strategy or fis
        try:
            yield self
        finally:
            self.time_index_strategy = tis
            self.freq_index_strategy = fis

    def _repr_markdown_(self):
        buf = BytesIO()
        fig, _ = self.plot()
        if fig is not None:
            fig.savefig(buf, format="png")
            plt.close(fig)  # prevent it from been shown in jupyter notebook inline automatically.
            buf.seek(0)
            img = base64.b64encode(buf.read())
            img = (
                f'#### Image\n'
                f'<div style="text-align: center">\n'
                f'<img src="data:image/png;base64,{img.decode("utf-8")}" alt="dyn-spectrum" align="center">\n'
                f"</div>"
            )
        else:
            img = ""
        max_ = np.amax(self.data)
        min_ = np.amin(self.data)
        return (
            f"### {self.__class__.__name__}\n\n"
            f"{img}\n\n"
            f"- intensity range: $[{num2tex(min_):.2g}, {num2tex(max_):.2g}]$\n"
            f"- time-frequency resolution: ${self.num_time_steps} \\times {self.num_freq_steps}$; \n"
            f"- bin size of time: ${num2tex(self.time_step):.3e}\\; \\mathrm{{s}}$; \n"
            f"- bin size of frequency: ${num2tex(self.freq_step):.3g}\\; \\mathrm{{MHz}}$; \n\n"
        )

    def is_empty(self):
        return self.data.size == 0

    def diag_length_squared(self):
        return self.num_time_steps ** 2 + self.num_freq_steps ** 2

    @staticmethod
    def _parse_index(index: slice | int, indexer: pl.DataFrame, indexer_name: str, index_strategy) -> slice:
        if not isinstance(index, slice) and not isinstance(index, numbers.Integral):
            raise IndexError("DynSpectrum object can only be indexed by integers and slices")

        if isinstance(index, numbers.Integral):
            axis_length = len(indexer)
            if index < -axis_length or index >= axis_length:
                raise IndexError(f"index {index} is out of bounds for {indexer_name} axis with size {axis_length}")
            if index < 0:
                index += axis_length
            index = slice(index, index+1)

        assert index.step is None, f"{indexer_name} slice with step is not supported"

        out_of_range_idx = len(indexer)
        if index.start is not None and index.stop is not None:
            if isinstance(index.start, numbers.Integral) and isinstance(index.stop, numbers.Integral):
                return index
            elif isinstance(index.start, numbers.Real) and isinstance(index.stop, numbers.Real):
                idx = (
                    indexer.filter(pl.col(indexer_name).is_between(index.start, index.stop, closed=index_strategy))
                    .select(pl.col("index"))
                )
                # The original order of the remaining rows is preserved for filter operations,
                # so we can use the first and last rows to get the start and stop indices.
                if len(idx) <= 0:
                    # by convention, indexing with slice should never throw an error.
                    return slice(0, 0)
                else:
                    return slice(idx[0, "index"], idx[-1, "index"] + 1)
            else:
                raise ValueError("start and stop of a time slice should be both integers or floats")
        else:
            if index.start is None:
                start_idx = 0
            else:
                if isinstance(index.start, numbers.Integral):
                    start_idx = index.start
                else:
                    if index_strategy in ('left', 'both'):
                        idx = indexer.filter(pl.col(indexer_name) >= index.start).select(pl.col("index"))
                    else:
                        idx = indexer.filter(pl.col(indexer_name) > index.start).select(pl.col("index"))

                    if len(idx) > 0:
                        start_idx = idx[0, "index"]
                    else:
                        start_idx = out_of_range_idx

            if index.stop is None:
                stop_idx = out_of_range_idx
            else:
                if isinstance(index.stop, numbers.Integral):
                    stop_idx = index.stop
                else:
                    if index_strategy in ('right', 'both'):
                        idx = indexer.filter(pl.col(indexer_name) <= index.stop).select(pl.col("index"))
                    else:
                        idx = indexer.filter(pl.col(indexer_name) < index.stop).select(pl.col("index"))

                    if len(idx) > 0:
                        stop_idx = idx[-1, "index"] + 1
                    else:
                        stop_idx = 0
            return slice(start_idx, stop_idx)

    def linear_normalize(self) -> Self:
        """将该动态谱的值线性归一化.

        :return: 归一化后的动态谱对象.

        .. note::
           使用线性归一化方法对观测的动态谱进行预处理并提供给 AI 算法并不一定合适, 更多的情况, 可能需要使用更加复杂的数据预处理方法.
           但是, 由于我们也使用该数据结构表示动态谱标注的 mask 等内容, 在表示为这些内容时, 提供线性归一化方法是比较方便的.
        """
        return DynSpectrum(linear_norm(self.data), times=self.times, frequencies=self.freqs,
                           time_index_strategy=self.time_index_strategy, freq_index_strategy=self.freq_index_strategy,
                           check=False, observed_location=self.observed_loc, observed_time=self.observed_time)

    def calc_stats(
            self,
            types: Collection[str | Tuple[str, dict]],
            transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
            default_if_empty: Optional[float | dict] = None,
            **kwargs
    ) -> Dict[str, Any]:
        """计算该动态谱内数据的统计信息. 支持 `scipy.stats` 包中的 'Summary Statistics' 类别中的列出的所有统计信息. 详情参见
        https://docs.scipy.org/doc/scipy/reference/stats.html#summary-statistics.

        :param types: 统计信息的方法名, 例如 `tmean`, `tvar` 等. 支持的方法参见 `scipy.stats` 模块的'Summary Statistics' 类别.
        每个类型可以使用字符串表示的名字给出, 也可以是一个元组, 元组的第一个元素是统计方法名, 元组的第二个元素是一个 dict,
        该字典中的键值对将作为该统计方法计算时使用的参数.
        :param transform: 在进行统计之前对数据进行预处理变换的函数.
        :param default_if_empty: 如果要计算的数据为空, 默认返回的值.
            可以设置为一个 dict, dict 的键值属于 types, 对应的值为该键的默认值; 当设置为一个非 dict 时, 该默认值应用于所有 types.
        :param kwargs: 所有 types 给出的统计数据计算时使用的公共参数.
        :return: 返回一个记录统计信息的字典. 字典的 key 是统计方法名, value 是该统计方法计算得到的结果.
        """
        res = {}

        data = self.data
        if len(types) > 0:
            data = data.flatten()  # 如果需要计算的统计方法列表为空, 则不会进行数据的拷贝.
            if transform is not None:
                data = transform(data)
                if np.ma.count(data) <= 0:
                    if isinstance(default_if_empty, dict):
                        return dict((k, default_if_empty.get(k, None)) for k in types)
                    else:
                        return dict((k, default_if_empty) for k in types)

        for method in types:
            if isinstance(method, str):
                method_name, args = method, {}
            else:
                method_name, args = method
            args.update(kwargs)
            method = import_class(method_name, package="scipy.stats")
            res[method_name] = method(data, **args)

        return res

    def plot(
            self,
            dpi: Optional[int | tuple[int, int]] = None,
            vertical_margin: Optional[float] = None,
            horizontal_margin: Optional[float] = None,
            min_fig_height: Optional[float] = None,
            min_fig_width: Optional[float] = None,
            ax: Optional[plt.Axes] = None,
            resize_figure: bool = True,
            xlabel: Optional[str] = "Time (s)",
            ylabel: Optional[str] = "Frequency (MHz)",
            title: Optional[str] = None,
            pcolormesh_kwargs: Optional[dict] = None,
    ) -> tuple[Optional[plt.Figure], Optional[plt.Axes]]:
        if self.is_empty():
            return None, ax

        if pcolormesh_kwargs is None:
            pcolormesh_kwargs = {}

        figwidth, figheight = None, None
        if ax is None or resize_figure:
            figwidth, figheight = self.calc_figure_size(dpi, vertical_margin, horizontal_margin,
                                                        min_fig_height, min_fig_width)
        if ax is None:
            fig = plt.figure(figsize=(figwidth, figheight), layout="constrained")
            ax = fig.add_subplot()
        else:
            fig = ax.get_figure()  # type: plt.Figure
            if resize_figure:
                fig.set_size_inches(figwidth, figheight)

        img = self.data.transpose()
        ax.pcolormesh(self.times, self.freqs, img, **pcolormesh_kwargs)

        if xlabel:
            ax.set_xlabel(xlabel)
        if ylabel:
            ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title)

        return fig, ax

    def calc_figure_size(
            self,
            dpi: int | tuple[int, int] = None,
            vertical_margin: float = None,
            horizontal_margin: float = None,
            min_fig_height: float = None,
            min_fig_width: float = None,
    ) -> (float, float):
        passed_in_kwargs = locals()
        fallback_defaults = {
            "dpi": 600,
            "vertical_margin": 0.05,
            "horizontal_margin": 0.05,
            "min_fig_height": 1.5,
            "min_fig_width": 2.0,
        }
        params = rcParams  # make it a local variable for faster access

        global_defaults = {}
        for key in fallback_defaults.keys():
            global_defaults[key] = params.get(f"{self.__class__.__name__}.plot.{key}", None)

        rc = overrides(
            fallback_defaults, global_defaults, passed_in_kwargs,
            keys=fallback_defaults.keys(),
            ignore_none=True)

        # noinspection PyShadowingNames
        def _calc_figure_size(dpi, vertical_margin, horizontal_margin, min_fig_height, min_fig_width):
            if isinstance(dpi, numbers.Number):
                dpi = (dpi, dpi)

            # noinspection PyTypeChecker
            figheight = self.num_freq_steps / dpi[1] + 2 * vertical_margin
            # noinspection PyTypeChecker
            figwidth = self.num_time_steps / dpi[0] + 2 * horizontal_margin
            s_h = min_fig_height / figheight
            s_w = min_fig_width / figwidth
            scale = max(s_h, s_w, 1.0)
            figwidth *= scale
            figheight *= scale
            return figwidth, figheight

        return _calc_figure_size(**rc)

    def to_dict(self) -> dict:
        return {
            'data': self.data,
            'times': self.times,
            'freqs': self.freqs,
            'time_index_strategy': self.time_index_strategy,
            'freq_index_strategy': self.freq_index_strategy,
            'check': False,
            'indexer_dtype': self.times.dtype.name,
            'time_block_size': self.time_block_size,
        }

    @classmethod
    def from_dict(cls, v):
        # data = v['data']
        # times = v['times']
        # freqs = v['freqs']
        # time_index_strategy = v['time_index_strategy']
        # freq_index_strategy = v['freq_index_strategy']
        # indexer_dtype = v['indexer_dtype']
        # check = v.get('check', False)
        # return cls(data, times, freqs, time_index_strategy, freq_index_strategy, check, indexer_dtype)
        data = v['data']  # type: np.ndarray
        if np.issubdtype(data.dtype, np.floating):
            data = data.astype(np.float32)

        return cls(
            data=data,
            times=v['times'],
            frequencies=v['freqs'],
            time_index_strategy=v['time_index_strategy'],
            freq_index_strategy=v['freq_index_strategy'],
            check=v.get('check', False),
            indexer_dtype=v['indexer_dtype'],
            time_block_size=v.get('time_block_size', None),
        )

    @classmethod
    def from_observed_fits(
            cls, filepath: Union[str, bytes, os.PathLike],
            merge_polarization_method: Literal['mean', 'scaled-mean'] = 'scaled-mean'
    ) -> Self:
        with fits.open(filepath, mode="readonly", memmap=True, lazy_load_hdus=True) as fp:
            header = fp[1].header
            stt_imjd = fp[0].header['STT_IMJD']
            stt_smjd = fp[0].header['STT_SMJD']
            stt_offs = fp[0].header['STT_OFFS']
            ra = fp[0].header['RA']
            dec = fp[0].header['DEC']
            obs_time = ObservedTime(stt_imjd=stt_imjd, stt_smjd=stt_smjd, stt_offs=stt_offs)
            obs_loc = ObservedLocation(ra, dec)
            time_step = header['TBIN']

            instance = fp[1].data['DATA']
            t1, t2, nr, nc, nl = instance.shape
            # 这里犯了个错误，将 mjd 直接与时间相加了，没有考虑到 mjd 的单位是 day，而时间是秒。
            # 由于再将 mjd 乘以 3600 * 24 转换为秒会产生较大的数，对模型开发并没有什么帮助，我们这里丢弃掉绝对时间，使用相对时间就好。
            # 在工程实现的时候, 可能需要知道预测的信号的绝对时间, 此时是需要具有 mjd 信息的. 这个流程因此可能需要重新设计.
            # times = np.arange(t1 * t2) * time_step + mjd
            times = np.arange(t1 * t2) * time_step
            freqs = fp[1].data[0]['DAT_FREQ']

            assert nl == 1, f"Got unexpected shape: {instance.shape}. The last dimension should be 1. "

            if nr != 1:
                # warnings.warn(f"Got unexpected shape: {instance.shape}. The third dimension (1-based) should be 1. "
                #               "Returning a list DynSpectrum object for each polarisations. ")
                assert fp[1].header['POL_TYPE'] in ('AABB', 'AABBCRCI')
                instance = merge_polarization(instance, merge_polarization_method)

            data = instance.reshape(t1 * t2, nc)
            assert header['NAXIS2'] * header['NSBLK'] == data.shape[0]
            return cls(data, times, freqs, observed_time=obs_time, observed_location=obs_loc, time_block_size=t2)

    @classmethod
    def from_observed_fil(cls, filepath: Union[str, bytes, os.PathLike]) -> Self:
        fil = FilReader(filepath)
        header = fil.header
        nsamples = header.nsamples
        nchans = header.nchans

        obs_time = ObservedTime(mjd=header.tstart)
        obs_loc = ObservedLocation(header.coord.ra.value, header.coord.dec.value)
        data = fil.read_block(0, header.nsamples).data
        assert data.ndim == 2 and (nchans, nsamples) == data.shape

        times = header.tsamp * np.arange(nsamples)
        freqs = header.fch1 + header.foff * np.arange(nchans)
        if header.foff < 0:
            data = np.rot90(data, -1)  # (num_time_steps, num_freq_steps)
            freqs = freqs[::-1]
        else:
            data = np.transpose(data)
        if any(s < 0 for s in data.strides):
            data = np.ascontiguousarray(data)
        r = cls(data, times, freqs, observed_time=obs_time, observed_location=obs_loc)
        r.nbits = header.nbits
        return r

    @staticmethod
    def check_args(data, times, frequencies):
        assert data.shape[0] == times.size and data.shape[1] == frequencies.size, \
            (f"data should have shape num_time_steps ({times.size}) x num_freq_steps ({frequencies.size}), "
             f"got {data.shape[0]} x {data.shape[1]}.")
        if times.size >= 2:
            time_steps = np.diff(times.astype(np.float64))
            assert time_steps[0] > 0 and np.allclose(time_steps, time_steps[0]), \
                (f"times should be monotonically increasing with evenly spaced step. Got time steps range in "
                 f"[{time_steps.min()}, {time_steps.max()}]")
        if frequencies.size >= 2:
            freq_steps = np.diff(frequencies)
            assert freq_steps[0] > 0 and np.allclose(freq_steps, freq_steps[0]), \
                (f"frequencies should be monotonically increasing with evenly spaced step. Got frequency steps "
                 f"range in [{freq_steps.min()}, {freq_steps.max()}]")
