# -*- coding: utf-8 -*-

import gc
import os
import sys
import json
import h5py
import glob
import torch
import typing
import numbers
import argparse
import warnings
import functools
import itertools
import threading
import hdf5plugin
import dataclasses
import numpy as np
import polars as pl
import multiprocessing
import matplotlib.pyplot as plt
from pathlib import Path
from torch import nn, Tensor
from datetime import datetime
from functools import partial
from abc import ABC, abstractmethod
from collections import defaultdict
from sklearn.linear_model import RANSACRegressor
from torch.utils.data import DataLoader
from typing import Self, Literal, Iterable, Callable
from dataclasses import dataclass, field, asdict
from skimage.measure import label as label_image
from scipy.optimize import curve_fit, OptimizeWarning
from skimage.color import label2rgb
from time import perf_counter
from scipy.interpolate import PchipInterpolator
from threading import Semaphore
from queue import Queue
from dataclasses_json import dataclass_json

from frbd.utils import get_resume_info, get_logger, rainbow_text
from frbd.base.config import extract_key_value_pairs
from frbd.config import CfgNode
from frbd.theory import delayed_frequencies
from frbd.config import rcParams
from frbd.data.ds import DynSpectrum, PhysicalParam, ObservedTime, ObservedLocation
from frbd.data.tools import Normalizer, Downsampler
from frbd.utils import overrides, linear_norm
from frbd.utils import map_structure, copy_to_device, imshow, synchronize_device
from frbd.model.base import inference_only
from frbd.model import create_model
from frbd.theory import kdm, scaled_signal_curve, arrive_times


if typing.TYPE_CHECKING:
    from frbd.model.swin import SwinYNetDetector as Detector


class VisualEnhancement:
    def __init__(
            self,
            downsample_factor: int | tuple[int, int] = 4,
            normalizer_kwargs: dict = None,
    ) -> None:
        disable = True if normalizer_kwargs is None else normalizer_kwargs.pop("disable", False)
        self.normalizer = identity if disable else Normalizer(**normalizer_kwargs)
        self.downsampler = Downsampler(factor=downsample_factor)

    def __call__(self, x: DynSpectrum):
        x = self.normalizer(x)
        x = self.downsampler(x)
        return x


# 输入到输出过程状态记录
@dataclass(kw_only=True)
class InferenceTrace:
    """
    该类用于存储推理过程中产生的所有需要保存的结果. 该类对象仅保存一个输入实例的数据, 不做 batch.
    因此, 需要保证 image 等字段没有 batch 维. 这样做是为了简单.
    通过 batch 输入提升显卡利用率不是本脚本关心的. 推理效率的优化放入另外的任务.
    """

    # 输入
    id: str | None = None
    obs_time: ObservedTime | None = None  # 该条观测的时间
    obs_loc: ObservedLocation | None = None  # 该条观测到的位置

    # 标签(可选, 模拟数据有, 非模拟数据无).
    cls_label: float | None = None  # [0.0, 1.0] 之间的概率值.
    dm_label: float | None = None
    toa_label: list[float] = field(default_factory=list)
    cnt_label: np.ndarray | None = None  # 脉冲数分布
    patch_cls_label: np.ndarray | None = None  # 保存分块后, 每个 patch 的分类标签.
    seg_label: np.ndarray | None = None  # 保存整个动态谱的语义分割标签.

    # 预处理
    x: DynSpectrum = None  # 输入的动态谱 (目前以 factor 为 2 下采样以适配 V100 显存). 如果设置为保存瘦身数据, 则不会保存该变量.
    image: np.ndarray = None  # 经过预处理(用于神经网络的直接输入), (C=1, T0, F0), 不保存. 需要的话可从 x 生成.
    x_slim: DynSpectrum = None  # x 的瘦身版. 如果设置为保存瘦身数据, 则保存该变量代替 x. 绘图一律使用该变量.

    # 神经网络推理
    cls_prob: float | None = None
    dm_value: float | None = None
    cnt_prob: np.ndarray | None = None
    patch_cls_prob: np.ndarray | None = None  # patch 拥有信号的概率. (T, F), e.g., (80, 32)
    seg_prob: np.ndarray | None = None  # (T0, F0), e.g., (7860, 2048)
    coords: tuple[np.ndarray, np.ndarray] | None = None,

    # 后处理与分析
    dm: list[PhysicalParam] = field(default_factory=list)
    toa: list[PhysicalParam] = field(default_factory=list)
    signal_probs: np.ndarray | None = None
    signal_labels: np.ndarray | None = None
    center_times: np.ndarray | None = None
    center_freqs: np.ndarray | None = None
    freq_ranges: np.ndarray | None = None

    # 为保存恢复服务的变量
    # 当保存瘦身后的对象时, 需要同时设置 times 和 freqs, 以避免原始分辨率下的时间和频率信息损失.
    # 由 __post_init__ 保证 这两个属性都不为 None, 但是允许初始化不设置这两个值, 则是自动从 x 中获取.
    times: np.ndarray = None
    freqs: np.ndarray = None

    # 其他常量
    model: str | None = None
    model_class: str | None = None
    init_args: dict | None = None
    grid_size: tuple[int, int] = (80, 32)  # 动态谱被划分为这样形状的网格。这个版本时间维度为第 0 维.
    patch_size: tuple[int, int] = (96, 64)  # 划分得到的网格中，每一格的大小

    def __post_init__(self):
        if self.x is not None:
            if self.times is None:
                self.times = self.x.times
            if self.freqs is None:
                self.freqs = self.x.freqs
        assert self.times is not None and self.freqs is not None, '`times` and `freqs` must be set.'

        # hdf5 的 chunksize 必须为 tuple, 否则会报错. 通过配置文件传入初始化时, 会被设置为 list.
        self.grid_size = tuple(self.grid_size)
        self.patch_size = tuple(self.patch_size)

    def apply_threshold(self, cls_prob: float = 0.5, patch_cls_prob: float = 0.5, seg_prob: float = 0.5):

        def _apply(value, thresh: float):
            if value is None:
                return value

            if np.allclose(thresh, 0.5):
                return value

            f_cls_prob = PchipInterpolator(
                x=np.array([0.0, thresh, 1.0], dtype=np.float32),
                y=np.array([0.0, 0.5, 1.0], dtype=np.float32))
            return f_cls_prob(value)

        self.cls_prob: float = _apply(self.cls_prob, cls_prob)
        self.patch_cls_prob: np.ndarray = _apply(self.patch_cls_prob, patch_cls_prob)
        self.seg_prob: np.ndarray = _apply(self.seg_prob, seg_prob)

    def save(self, path: str | os.PathLike | None, mode: str = 'a'):
        if path is None:
            return
        self.save_hdf5(path, mode)

    def save_hdf5(self, path: str | os.PathLike, mode: str = 'a'):
        # 尝试了多种参数组合, 发现使用
        #     hdf5plugin.Blosc2(cname='zstd', clevel=5, filters=hdf5plugin.Blosc2.NOFILTER)
        # 压缩效果最好
        input_ds_kw = dict(
            shuffle=False,
            # compression=hdf5plugin.Blosc2(clevel=5, filters=hdf5plugin.Blosc2.BITSHUFFLE),
            # compression=hdf5plugin.Blosc2(cname='lz4', clevel=5, filters=hdf5plugin.Blosc2.NOFILTER),
            compression=hdf5plugin.Blosc2(cname='zstd', clevel=5, filters=hdf5plugin.Blosc2.NOFILTER),
            # compression=hdf5plugin.Blosc2(cname='blosclz', clevel=5, filters=hdf5plugin.Blosc2.NOFILTER),
            # compression=hdf5plugin.Blosc2(cname='zlib', clevel=5, filters=hdf5plugin.Blosc2.NOFILTER),
            # compression=hdf5plugin.Blosc2(cname='lz4hc', clevel=5, filters=hdf5plugin.Blosc2.NOFILTER),
            # compression='gzip',
            # compression_opts=5,
        )
        axis_ds_kw = dict(
            shuffle=False,
            compression=hdf5plugin.Blosc2(cname='zstd', clevel=5, filters=hdf5plugin.Blosc2.BITSHUFFLE),
            # compression=hdf5plugin.Blosc2(cname='zstd', clevel=5, filters=hdf5plugin.Blosc2.DELTA),
            # compression=hdf5plugin.Blosc2(cname='zstd', clevel=5, filters=hdf5plugin.Blosc2.SHUFFLE),
            # compression=hdf5plugin.Blosc2(cname='blosclz', clevel=5, filters=hdf5plugin.Blosc2.BITSHUFFLE),
            # compression=hdf5plugin.Blosc2(cname='blosclz', clevel=5, filters=hdf5plugin.Blosc2.SHUFFLE),
            # shuffle=True,
            # compression='gzip',
            # compression_opts=5,
        )
        prob_ds_kw = dict(
            # shuffle=True,
            shuffle=False,
            scaleoffset=2,
            compression=hdf5plugin.Blosc2(cname='zstd', clevel=5, filters=hdf5plugin.Blosc2.NOFILTER),
            # compression=hdf5plugin.Blosc2(cname='zstd', clevel=5, filters=hdf5plugin.Blosc2.SHUFFLE),
            # compression=hdf5plugin.Blosc2(cname='zstd', clevel=5, filters=hdf5plugin.Blosc2.BITSHUFFLE),
        )
        sparse_ds_kw = dict(
            # shuffle=True,
            # compression='gzip',
            shuffle=False,
            compression=hdf5plugin.Blosc2(cname='zstd', clevel=5, filters=hdf5plugin.Blosc2.SHUFFLE),
        )

        with h5py.File(path, mode=mode) as root:
            root.attrs['type'] = 'SwinYNetInferenceTrace'

            # Model
            if self.model is not None:
                root.attrs["model"] = self.model
            if self.model_class is not None:
                root.attrs["model_class"] = self.model_class
            if self.init_args is not None:
                root.attrs["init_args"] = repr(self.init_args)
            root.attrs['grid_size'] = self.grid_size
            root.attrs['patch_size'] = self.patch_size

            # Input
            input_grp = root.require_group('input')
            input_grp.attrs['id'] = self.id
            if self.obs_time is not None:
                input_grp.attrs['stt_imjd'] = self.obs_time.stt_imjd
                input_grp.attrs['stt_smjd'] = self.obs_time.stt_smjd
                input_grp.attrs['stt_offs'] = self.obs_time.stt_offs
            if self.obs_loc is not None:
                input_grp.attrs['ra'] = self.obs_loc.ra
                input_grp.attrs['dec'] = self.obs_loc.dec

            x_grp = input_grp.require_group('x')
            if self.x_slim is not None:
                x = self.x_slim
                x_grp.attrs['slim'] = True
            else:
                assert self.x is not None, 'both `x` and `x_slim` attributes of this object are None.'
                x_grp.attrs['slim'] = False
                x = self.x
            s = x.shape
            data = x_grp.require_dataset('data', shape=s, chunks=s, dtype=x.data.dtype, **input_ds_kw)
            data[:] = x.data
            times_ = x_grp.require_dataset('times', shape=s[0], chunks=s[0], dtype=x.times.dtype, **axis_ds_kw)
            times_[:] = x.times
            freqs_ = x_grp.require_dataset('freqs', shape=s[1], chunks=s[1], dtype=x.freqs.dtype, **axis_ds_kw)
            freqs_[:] = x.freqs

            label_grp = root.require_group('label')
            if self.cls_label is not None:
                label_grp.attrs['cls_label'] = self.cls_label
            if self.dm_label is not None:
                label_grp.attrs['dm_label'] = self.dm_label
            if self.toa_label:
                label_grp.attrs['toa_label'] = np.array(self.toa_label, dtype=np.float32)
            if self.cnt_label is not None:
                label_grp.attrs['cnt_label'] = self.cnt_label
            if self.patch_cls_label is not None:
                s = self.patch_cls_label.shape
                patch_cls_label = label_grp.require_dataset('patch_cls_label', shape=s, chunks=s, dtype=np.float32,
                                                            **prob_ds_kw)
                patch_cls_label[:] = self.patch_cls_label
            if self.seg_label is not None:
                s = self.seg_label.shape
                seg_label = label_grp.require_dataset('seg_label', shape=s, chunks=s, dtype=np.float32, **prob_ds_kw)
                seg_label[:] = self.seg_label

            # Output
            output_grp = root.require_group('output')
            if self.dm_value is not None:
                output_grp.attrs['dm_value'] = self.dm_value
            if self.dm:
                output_grp.attrs['dm'] = np.array([z.value for z in self.dm], dtype=np.float32)
                output_grp.attrs['dm_err'] = np.array([z.err for z in self.dm], dtype=np.float32)
            if self.toa:
                output_grp.attrs['toa'] = np.array([z.value for z in self.toa], dtype=np.float32)
                output_grp.attrs['toa_err'] = np.array([z.err for z in self.toa], dtype=np.float32)
            if self.cls_prob is not None:
                output_grp.attrs['cls_prob'] = self.cls_prob
            if self.cnt_prob is not None:
                output_grp.attrs['cnt_prob'] = self.cnt_prob
            if self.freq_ranges is not None:
                output_grp.attrs['freq_ranges'] = self.freq_ranges
            if self.center_times is not None:
                output_grp.attrs['center_times'] = self.center_times
            if self.center_freqs is not None:
                output_grp.attrs['center_freqs'] = self.center_freqs

            if self.patch_cls_prob is not None:
                patch_cls_prob = output_grp.require_dataset(
                    'patch_cls_prob', shape=self.grid_size, chunks=self.grid_size, dtype=np.float32, **prob_ds_kw)
                patch_cls_prob[:] = self.patch_cls_prob

            if self.seg_prob is not None:
                shape = self.seg_prob.shape
                seg_prob = output_grp.require_dataset('seg_prob', shape=shape, chunks=shape,
                                                      dtype=np.float32, **prob_ds_kw)
                seg_prob[:] = self.seg_prob

            if self.coords is not None:
                coord = np.vstack(self.coords, dtype=np.int32)
                coord_ = output_grp.require_dataset('coords', shape=coord.shape, chunks=coord.shape, dtype=coord.dtype,
                                                    shuffle=True, compression="gzip", compression_opts=5,)
                coord_[:] = coord

            if self.signal_probs is not None:
                shape = self.signal_probs.shape
                signal_probs = output_grp.require_dataset(
                    'signal_probs', shape=shape, chunks=shape, dtype=np.float32, scaleoffset=3, **sparse_ds_kw)
                signal_probs[:] = self.signal_probs

            if self.signal_labels is not None:
                shape = self.signal_labels.shape
                signal_labels = output_grp.require_dataset(
                    'signal_labels', shape=shape, chunks=shape, dtype=np.uint8, scaleoffset=0, **sparse_ds_kw)
                signal_labels[:] = self.signal_labels

    def extract_physical_parameters(
            self,
            pixel_threshold: float = 0.5,
            max_fit_cond: float = 1e10,
            min_dm_val: float = 0.5,
            dm_max_err: float = 30.0,
            toa_max_err: float = 0.1,
            min_signal_time_span: float = 0.02,
            min_signal_freq_span: float = 30.0,
            min_fit_points: int = 800,
            max_num_pulses: int = 12,
            max_num_fit_trials: int = 30,
    ) -> None:
        assert (min_dm_val > 0.0 and dm_max_err > 0 and toa_max_err > 0 and
                min_signal_time_span > 0 and min_signal_freq_span > 0 and min_fit_points > 2 and
                max_num_pulses > 0 and max_num_fit_trials > 0 and max_fit_cond > 0 and 0 < pixel_threshold < 1)

        def threshold_segmentation(signals, thresh):
            return np.greater(signals, thresh)

        def check_frb_param(toa_, dm_) -> bool:
            if (dm_.err is not None and dm_.err > dm_max_err) or (toa_.err is not None and toa_.err > toa_max_err):
                return False
            return True

        def extract_signal_masks(signal_segm_) -> list[np.ndarray]:
            instance_seg_labels, num_comp = label_image(signal_segm_, connectivity=2, return_num=True)
            masks = []
            if num_comp > 0:
                class_counts = np.bincount(instance_seg_labels.flat)
                largest_cc_indexes_ = np.flip(np.argsort(class_counts[1:])) + 1
                largest_cc_indexes = largest_cc_indexes_[class_counts[largest_cc_indexes_] > min_fit_points]
                for i in largest_cc_indexes:
                    masks.append(instance_seg_labels == i)
            return masks  # noqa

        signal_probs = np.zeros(self.seg_prob.shape, dtype=np.float32)
        instance_labels = np.zeros(self.seg_prob.shape, dtype=np.uint8)
        center_times = []
        center_freqs = []
        freq_ranges = []

        signal_segm = threshold_segmentation(self.seg_prob, pixel_threshold)
        signal_masks = extract_signal_masks(signal_segm)

        instance_idx = 1
        for m in signal_masks[:max_num_pulses]:
            clean_signal = DynSpectrum(m, self.times, self.freqs)
            r = clean_signal.fit_frb_params(
                min_fit_points=min_fit_points,
                min_signal_time_span=min_signal_time_span,
                min_signal_freq_span=min_signal_freq_span,
            )
            if r is None:
                continue

            dm, toa, (time_coords, freqs_coords) = r
            if check_frb_param(toa, dm):
                instance_labels[m] = instance_idx
                signal_probs[m] = self.seg_prob[m]
                freq_range = freqs_coords.min(), freqs_coords.max()
                center_freq = (freq_range[0] + freq_range[1]) / 2
                center_time = arrive_times(center_freq, toa.value, self.freqs[-1], dm.value)
                center_times.append(center_time)
                center_freqs.append(center_freq)
                freq_ranges.append(freq_range)
                self.dm.append(dm)
                self.toa.append(toa)
                instance_idx += 1

        if len(self.dm) == 0:
            # 实例分割抽取脉冲失败, 回退到简单的拟合
            ransac = RANSACRegressor()
            alpha = np.zeros(2, dtype=np.float64)
            beta = np.zeros(2, dtype=np.float64)
            signal_weights = []

            next_time_index, next_freq_index = np.nonzero(signal_segm)
            while len(next_time_index) >= min_fit_points and instance_idx <= max_num_pulses:
                time_index = next_time_index
                freq_index = next_freq_index

                times_coords = self.times[time_index]
                freqs_coords = self.freqs[freq_index]
                ransac.fit(np.reshape(freqs_coords ** (-2), (-1, 1)), times_coords)

                inlier_mask = ransac.inlier_mask_
                times_coords = times_coords[inlier_mask]
                freqs_coords = freqs_coords[inlier_mask]
                time_index = time_index[inlier_mask]
                freq_index = freq_index[inlier_mask]
                signal_segm[time_index, freq_index] = 0
                next_time_index, next_freq_index = np.nonzero(signal_segm)

                # 如果需要根据脉冲时间长度或频率带宽过滤, 请在该行以下编写相关逻辑
                if (times_coords.max() - times_coords.min() < min_signal_time_span or
                        freqs_coords.max() - freqs_coords.min() < min_signal_freq_span):
                    continue

                slope = ransac.estimator_.coef_[0]
                intercept = ransac.estimator_.intercept_
                dm = slope / kdm
                toa = intercept + slope * self.freqs[-1] ** (-2)

                if dm < min_dm_val:
                    continue

                # 在进行 curve_fit 拟合前, 需要对拟合的参数进行平移和缩放, 使得参数不为 0, 且两个参数在相同的尺度上. 这样有利于拟合得到的
                # 不确定性协方差矩阵的条件数比较小, 更容易判断拟合效果.
                if np.abs(toa) < 0.2:
                    beta[0] = np.sign(toa) * 2.0
                else:
                    beta[0] = 0.0

                alpha[0] = 1.0 / (toa - beta[0])
                alpha[1] = 1.0 / (dm - beta[1])

                with warnings.catch_warnings():
                    warnings.simplefilter("error", OptimizeWarning)
                    try:
                        # noinspection PyTupleAssignmentBalance
                        popt, pcov = curve_fit(
                            f=partial(scaled_signal_curve, alpha=alpha, beta=beta, ref_freq=self.freqs[-1]),
                            xdata=times_coords,
                            ydata=freqs_coords,
                            p0=np.ones(2, dtype=np.float64),
                        )
                        # 当条件数很大时, 拟合不可靠. 过滤掉这样的结果
                        cond = np.linalg.cond(pcov)
                        if not np.isfinite(cond) or cond > max_fit_cond:
                            continue
                    except (OptimizeWarning, ValueError, RuntimeError) as e:
                        warnings.warn(f"Fit parameters failed: {e}")
                        continue

                perr = np.sqrt(np.diag(pcov)) / alpha
                toa, dm = (popt + beta) / alpha
                toa = PhysicalParam(toa, perr[0])
                dm = PhysicalParam(dm, perr[1])
                if check_frb_param(toa, dm):
                    instance_labels[time_index, freq_index] = instance_idx
                    signal_probs[time_index, freq_index] = self.seg_prob[time_index, freq_index]
                    signal_weights.append(-len(time_index))
                    freq_range = freqs_coords.min(), freqs_coords.max()
                    center_freq = (freq_range[0] + freq_range[1]) / 2
                    center_time = arrive_times(center_freq, toa.value, self.freqs[-1], dm.value)
                    center_times.append(center_time)
                    center_freqs.append(center_freq)
                    freq_ranges.append(freq_range)
                    self.dm.append(dm)
                    self.toa.append(toa)
                    instance_idx += 1

            if (signal_weights and
                    any(prev > cur for prev, cur in zip(signal_weights, signal_weights[1:], strict=False))):
                sort_index = np.argsort(signal_weights)
                self.dm = [self.dm[i] for i in sort_index]
                self.toa = [self.toa[i] for i in sort_index]
                center_times = np.asarray(center_times)[sort_index]
                center_freqs = np.asarray(center_freqs)[sort_index]
                freq_ranges = [freq_ranges[i] for i in sort_index]

        if len(self.dm) > 0:
            self.signal_probs = signal_probs
            self.signal_labels = instance_labels
            self.center_times = np.asarray(center_times)
            self.center_freqs = np.asarray(center_freqs)
            self.freq_ranges = np.asarray(freq_ranges)

    def is_positive(self) -> bool:
        return self.cls_prob > 0.5

    def slim(self, downsampler: callable) -> Self:
        """
        为作图或者保存该对象, 对该对象进行瘦身以减小开销.
        :param downsampler: 对原始输入动态谱进行下采样的对象.
        :return: 瘦身后的对象
        """
        if self.x_slim is not None:
            return self
        return dataclasses.replace(self, x_slim=downsampler(self.x))

    def plot(
            self,
            dpi: int | tuple[int, int] = None,
            vertical_margin: float = None,
            horizontal_margin: float = None,
            min_fig_height: float = None,
            min_fig_width: float = None,
            text_axes_height_ratio: float = 0.3,
            xlabel: str = "Time (s)",
            ylabel: str = "Frequency (MHz)",
            title: str = None,
    ) -> plt.Figure:
        signal_colors = (
            'green',
            'red',
            'blue',
            'pink',
            'yellow',
            'magenta',
            'indigo',
            'darkorange',
            'cyan',
            'yellowgreen',
        )

        axis_names = [
            ['summary', 'time_series'],
            ['input', 'dedisp'],
            ['seg', 'decision'],
        ]
        # if self.patch_cls_label is not None or self.seg_label is not None:
        #     axis_names.append(['seg_label', 'patch_cls_label'])

        fig_grid_rows = len(axis_names)
        height_ratio = np.ones(fig_grid_rows, dtype=np.float32)
        height_ratio[0] = text_axes_height_ratio

        figwidth, figheight = self.calc_figure_size(
            nrows=fig_grid_rows, dpi=dpi, vertical_margin=vertical_margin, horizontal_margin=horizontal_margin,
            min_fig_height=min_fig_height, min_fig_width=min_fig_width, text_axes_height_ratio=text_axes_height_ratio,
        )
        fig = plt.figure(figsize=(figwidth, figheight), layout="constrained")
        axd = fig.subplot_mosaic(axis_names, height_ratios=height_ratio)

        for i in range(1, len(axis_names)):
            ax0 = axd[axis_names[i][0]]
            ax1 = axd[axis_names[i][1]]
            ax1.sharey(ax0)
        ax0 = axd['input']
        ax1 = axd['dedisp']
        for i in range(2, fig_grid_rows):
            axd[axis_names[i][0]].sharex(ax0)
            axd[axis_names[i][1]].sharex(ax1)
        axd['time_series'].sharex(ax1)

        # summary text of this inference
        ax: plt.Axes = axd['summary']
        # ax.set_xticks([])
        # ax.set_yticks([])
        ax.axis([0, 10, 0, 5])
        ax.set_axis_off()
        ax.text(0, 4.3, f'ID: {self.id}', fontsize=12)  # todo: add observation time and location?
        pred_label = self.cls_prob > 0.5
        if self.cls_label is not None:
            cls_label = self.cls_label > 0.5
            decision_color = 'green' if cls_label == pred_label else 'red'
        else:
            decision_color = 'black'
        rainbow_text(
            ax, 0, 3.3,
            texts=['Decision:', f'{"Positive" if self.cls_prob > 0.5 else "Negative"}',
                   f"({self.cls_prob * 100:.2f}%)"],
            colors=['black', decision_color, 'black'], fontsize=12)
        if self.dm_label:
            ax.text(0, 2.3, 'Labels:', fontsize=12)
            ax.text(0, 1.3,
                    f'  • DM: ${self.dm_label:.2f} \\, \\mathrm{{pc}} \\cdot \\mathrm{{cm}}^{{-3}}$', fontsize=12)
            ax.text(0, 0.3, f'  • ToA: ${self.toa_label[0]:.4f} \\, \\mathrm{{s}}$', fontsize=12)

        if self.dm:
            if len(self.dm) > 3:
                ax.text(5, 3.3, f'Pulses (top 3 from {len(self.dm)}):', fontsize=12)
            else:
                ax.text(5, 3.3, 'Pulses:', fontsize=12)
            for dm, toa, y in zip(self.dm, self.toa, np.arange(2.3, -0.3, -1)):
                ax.text(5, y,
                        f'  • DM = ${dm.value:.2f} \\, \\mathrm{{pc}} \\cdot \\mathrm{{cm}}^{{-3}}$, '
                        f'ToA = ${toa.value:.4f} \\, \\mathrm{{s}}$', fontsize=12)
        else:
            rainbow_text(
                ax, 5, 3.3,
                texts=['No pulse detected', 'from the predicted signal mask'],
                colors=['red', 'black'], fontsize=10)
            if pred_label:
                ax.text(5, 2.3, 'This is probably due to the limitations of the \n'
                                'post-processing code rather than the AI model. ', fontsize=10)

        # num_freq_steps = self.freqs.size
        # num_time_steps = self.times.size
        # x_shape = (num_time_steps, num_freq_steps)

        # input dynamic spectrum
        ax: plt.Axes = axd['input']
        x = self.x if self.x_slim is None else self.x_slim
        x.plot(ax=ax, resize_figure=False, xlabel=None, ylabel=ylabel)

        ref_time = None
        ref_freq = None
        indicator_toas = None
        if self.dm:
            fitted = True
            dm = self.dm[0].value
            # noinspection PyTypeChecker
            indicator_toas = [a.value for a in self.toa]
            if len(indicator_toas) > 1:
                for i in range(1, len(indicator_toas)):
                    subset = sorted(indicator_toas[:i+1])
                    if subset[-1] - subset[0] < 0.3:
                        continue
                    else:
                        indicator_toas = subset
                        break
            ref_time = self.center_times[0]
            ref_freq = self.center_freqs[0]
        else:
            fitted = False
            dm = self.dm_value
            sig_segment = self.seg_prob > 0.5
            labels, ncc = label_image(sig_segment, return_num=True, connectivity=2)

            success = False
            if ncc > 0:
                # 进入这个分支, 说明存在最大的成分, 但是因为某种原因拟合失败了.
                # 因此这里不再进行拟合, 而是参数直接从这个分支中找到中心点.
                largest_cc = labels == np.argmax(np.bincount(labels.flat)[1:]) + 1
                _, freq_index = np.nonzero(largest_cc)
                freq_index = np.unique(freq_index)
                mid_freq_idx = int(np.floor((freq_index.max() + freq_index.min()) / 2))
                freq_slice = slice(max(0, mid_freq_idx - 2), mid_freq_idx + 2)
                series = largest_cc[:, freq_slice]
                time_index, _ = np.nonzero(series)
                if len(time_index) > 0:
                    mid_time_idx = int(np.floor((time_index.max() + time_index.min()) / 2))
                    ref_time = self.times[mid_time_idx]
                    ref_freq = self.freqs[mid_freq_idx]
                    indicator_toas = [arrive_times(self.freqs[-1], ref_time, ref_freq, dm=dm)]
                    success = True

            if not success:
                ref_time = (self.times[0] + self.times[-1]) / 2.0
                ref_freq = (self.freqs[0] + self.freqs[-1]) / 2.0
                indicator_toas = None

        assert ref_time is not None and ref_freq is not None

        for indicator_line in self.signal_indicator(dm, indicator_toas, 0.1):
            ax.plot(*indicator_line, '-.', color='0.7', linewidth=1.0)

        # noinspection PyTypeChecker
        x_dedisp = x.dedisperse(dm=dm, ref_time=ref_time, ref_freq=ref_freq)
        ax: plt.Axes = axd['dedisp']
        x_dedisp.plot(ax=ax, resize_figure=False, xlabel=xlabel if fig_grid_rows == 2 else None, ylabel=None,
                      pcolormesh_kwargs=dict(vmin=0.0, vmax=1.0))

        if indicator_toas is not None:
            delay_time = arrive_times(self.freqs[-1], ref_time, ref_freq, dm) - ref_time
            indicator_ref_time = np.asarray(indicator_toas) - delay_time
            for indicator_line in self.signal_indicator(0.0, indicator_ref_time, 0.1):
                ax.plot(*indicator_line, '-.', color='0.7', linewidth=1.0)

        ax: plt.Axes = axd['time_series']
        freq_ranges = self.freq_ranges if self.freq_ranges is not None else [(0, x.freqs.size)]
        for color, (freq_start, freq_end) in zip(signal_colors[:3], freq_ranges, strict=False):
            selected_data = x_dedisp[:, freq_start:freq_end]
            selected_data = selected_data.data.mean(axis=1)
            ax.plot(x.times, selected_data, color=color)

        # decision/parsed results and/or labels
        ax: plt.Axes = axd['decision']
        if self.signal_labels is not None and self.signal_probs is not None:
            # image_label_overlay = label2rgb(self.signal_labels.T, bg_label=0, bg_color='white')
            image = 0.5 + 0.5 * (1.0 - linear_norm(self.seg_prob.T))
            image_label_overlay = label2rgb(
                label=self.signal_labels.T,
                image=image,
                alpha=0.5,
                colors=signal_colors,
                bg_color='white',
                bg_label=0,
            )
            ax.pcolormesh(self.times, self.freqs, image_label_overlay)

        guide_plotted = False
        g = None
        for guide in self.signal_guide():
            g = ax.plot(*guide, '-.', color='black', linewidth=0.5)  # noqa
            guide_plotted = True

        if guide_plotted:
            decision_axes_title = 'segmentation masks & dispersion curves'
            ax.legend(handles=g, labels=['label'], loc='upper right')
        else:
            decision_axes_title = 'segmentation masks'

        # predicted segmentation (pixel-wise)
        ax: plt.Axes = axd['seg']  # noqa
        x = DynSpectrum(self.seg_prob, self.times, self.freqs)
        x.plot(ax=ax, resize_figure=False, xlabel=xlabel if fig_grid_rows == 2 else None, ylabel=ylabel,
               pcolormesh_kwargs=dict(vmin=0.0, vmax=1.0))

        for i in range(1, fig_grid_rows):
            axd[axis_names[i][1]].set_ylabel(None)
            axd[axis_names[i][1]].tick_params('y', labelleft=False)
        for i in range(fig_grid_rows - 1):
            for j in range(2):
                axd[axis_names[i][j]].set_xlabel(None)
                axd[axis_names[i][j]].tick_params('x', labelbottom=False)

        start_time = self.times[0]
        end_time = self.times[-1]
        min_freq = self.freqs[0]
        max_freq = self.freqs[-1]
        for i in range(1, fig_grid_rows):
            for j in range(2):
                axd[axis_names[i][j]].set_xlim(start_time, end_time)
                axd[axis_names[i][j]].set_ylim(min_freq, max_freq)

        axd['input'].set_title("input dynamic spectrum")  # noqa
        axd['decision'].set_title(decision_axes_title)  # noqa
        axd['seg'].set_title("predicted signal mask")  # noqa
        if fitted:
            axd['dedisp'].set_title("de-dispersed (fitted)")  # noqa
        else:
            axd['dedisp'].set_title("de-dispersed (direct)")

        if title:
            fig.suptitle(title)

        return fig

    def calc_figure_size(
            self,
            nrows: int,
            dpi: int | tuple[int, int] = None,
            vertical_margin: float = None,
            horizontal_margin: float = None,
            vertical_sep: float = None,
            horizontal_sep: float = None,
            min_fig_height: float = None,
            min_fig_width: float = None,
            text_axes_height_ratio: float = None,
    ) -> (float, float):
        passed_in_kwargs = locals()
        fallback_defaults = {
            "dpi": 500,
            "vertical_margin": 0.05,
            "horizontal_margin": 0.05,
            "vertical_sep": 0.05,
            "horizontal_sep": 0.05,
            "min_fig_height": 1.5,
            "min_fig_width": 2.0,
            "text_axes_height_ratio": 0.31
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
        def _calc_figure_size(
                dpi: int | tuple[int, int],
                vertical_margin: int, horizontal_margin: int, vertical_sep: int, horizontal_sep: int,
                min_fig_height: int, min_fig_width: int, text_axes_height_ratio: float):
            if isinstance(dpi, numbers.Number):
                dpi = (dpi, dpi)

            num_freq_steps = self.freqs.size
            num_time_steps = self.times.size

            img_row_height = num_freq_steps / dpi[1]
            text_row_height = text_axes_height_ratio * img_row_height
            figwidth = num_time_steps / dpi[0] + 2 * horizontal_margin + horizontal_sep
            figheight = nrows * img_row_height + 2 * vertical_margin + vertical_sep * (nrows - 1) + text_row_height
            s_h = min_fig_height / figheight
            s_w = min_fig_width / figwidth
            scale = max(s_h, s_w, 1.0)
            figwidth *= scale
            figheight *= scale
            return figwidth, figheight

        return _calc_figure_size(**rc)

    def signal_guide(self) -> list[tuple[np.ndarray, np.ndarray]]:
        dm = self.dm_label
        res = []
        min_freq = self.freqs[0]
        max_freq = self.freqs[-1]
        f0 = max_freq
        for t0 in self.toa_label:
            t = self.times
            if np.isclose(dm, 0.0):
                f = self.freqs
                t = t0 * np.ones_like(self.freqs)
            else:
                with warnings.catch_warnings(action='ignore', category=RuntimeWarning):
                    f = delayed_frequencies(t, t0, f0, dm)
                m = np.logical_and(f >= min_freq, f <= max_freq)
                t = t[m]
                f = f[m]
            res.append((t, f))
        return res

    def signal_indicator(
            self, dm: numbers.Real, toa: numbers.Real | list[numbers.Real], half_width: numbers.Real
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        if isinstance(toa, numbers.Number):
            toa = [toa]
        if toa is None or len(toa) == 0:
            return []

        res = []
        min_freq = self.freqs[0]
        max_freq = self.freqs[-1]
        f0 = max_freq
        toa = sorted(toa)
        toas = [toa[0] - half_width, toa[-1] + half_width]

        for t0 in toas:
            t = self.times
            if np.isclose(dm, 0.0):
                f = self.freqs
                t = t0 * np.ones_like(self.freqs)
            else:
                with warnings.catch_warnings(action='ignore', category=RuntimeWarning):
                    f = delayed_frequencies(t, t0, f0, dm)
                m = np.logical_and(f >= min_freq, f <= max_freq)
                t = t[m]
                f = f[m]
            res.append((t, f))
        return res

    def print_decision(self, printer=print):
        if self.dm and self.toa:
            printer(f"predictions of {self.id}: prob(cls) = {self.cls_prob:.4f}, "
                    f"dm = {self.dm[0]:.2f}, toa = {self.toa[0]:.4f}")
        else:
            printer(f"predictions of {self.id}: prob(cls) = {self.cls_prob:.4f}")

    def print_labels(self, printer=print):
        if self.cls_label is not None:
            if self.dm_label is not None and self.toa_label:
                printer(f"labels of {self.id}: cls = {self.cls_label:.4f}, "
                        f"dm = {self.dm_label:.2f}, toa = {self.toa_label[0]:.4f}")
            else:
                printer(f"labels of {self.id}: cls = {self.cls_label}")

    def summary(self):
        r = {}
        if self.dm:
            r['dm'] = self.dm[0]
        if self.toa:
            r['toa'] = self.toa[0]
        if self.dm_label is not None:
            r['dm_label'] = self.dm_label
        if self.toa_label:
            r['toa_label'] = self.toa_label[0]
        return r

    def print_summary(self):
        print(f"prediction summary for {self.id!r}: ")
        for k, v in self.summary().items():
            if k.startswith('dm'):
                print(f"  - {k} = {v:.2f}")
            elif k.startswith('toa'):
                print(f"  - {k} = {v:.4f}")
            else:
                print(f"  - {k} = {v}")

    def crop_cls_feature_map_to_dynspectrum(self, category: Literal['prob', 'label']):
        crop_times = np.reshape(self.times, (-1, self.patch_size[0])).mean(axis=1)
        crop_freqs = np.reshape(self.freqs, (-1, self.patch_size[1])).mean(axis=1)
        match category:
            case 'label':
                return DynSpectrum(self.patch_cls_label, crop_times, crop_freqs)
            case 'prob':
                return DynSpectrum(self.patch_cls_prob, crop_times, crop_freqs)
            case _:
                raise ValueError(f"invalid category: {category}")

    def count_pulses(self) -> int | None:
        if self.cnt_prob is None:
            return None
        return int(np.argmax(self.cnt_prob))

# 每个实例输出的核心数据以及一些关联信息. 这些关联信息方便导入设计的数据库
# 根据数据库的 Predictions 表设计该类. 用于将一个实例的预测结果方便转换为一条数据记录, 方便导入到数据库中
@dataclass_json
@dataclass
class DetectionRecord:
    id: str
    prob: float
    label: int
    dm: float | None
    dm_err: float | None
    toa: float | None
    toa_err: float | None

    dm_net: float | None
    cnt_net: int | None

    model: str
    completed_at: str | datetime
    mjd: float | None
    ra: str | None
    dec: str | None
    image: str | None = None
    trace: str | None = None

    @classmethod
    def from_inference_unit(cls, xs: list[InferenceTrace]) -> list[list[Self]]:
        """
        从一个预测单元抽取所有脉冲(如果有的话), 或者所有判断为正例的片段. 如果所有片段均被判别为负例, 则记录最有可能为正例的片段,
        使得每一个预测单元至少有一条记录.
        :param xs:
        :return:
        """

        if not xs:
            return []

        for data in xs:
            if data.dm_value is not None:
                data.dm_value *= 1000.0

        is_positive = False
        records = [[] for _ in range(len(xs))]
        for chunk_id, x in enumerate(xs):
            assert x.id is not None, \
                "can not create PredictionRecord object from a InferenceTrace object without an ID."
            is_positive = is_positive or x.is_positive()  # 任意一个判断为正例, 这整个文件被认为是正例

            added = False  # 标记当前正例片段是否已经被记录.
            for dm, toa in zip(x.dm, x.toa):
                records[chunk_id].append(cls(
                    id=x.id,
                    prob=x.cls_prob,
                    label=int(x.is_positive()),
                    dm=dm.value,
                    dm_err=dm.err,
                    toa=toa.value,
                    toa_err=toa.err,
                    dm_net=x.dm_value,
                    cnt_net=x.count_pulses(),
                    model=x.model,
                    completed_at=datetime.now(),
                    mjd=x.obs_time.to_mjd() if x.obs_time is not None else None,
                    ra=x.obs_loc.ra if x.obs_loc is not None else None,
                    dec=x.obs_loc.dec if x.obs_loc is not None else None,
                ))
                added = True

            # 所有正例片段都被记录: 如果一个文件中有多个正例片段, 它们都会被记录.
            if not added and x.is_positive():
                records[chunk_id].append(cls(
                    id=x.id,
                    prob=x.cls_prob,
                    label=1,
                    dm=None,
                    dm_err=None,
                    toa=None,
                    toa_err=None,
                    dm_net=x.dm_value,
                    cnt_net=x.count_pulses(),
                    model=x.model,
                    completed_at=datetime.now(),
                    mjd=x.obs_time.to_mjd() if x.obs_time is not None else None,
                    ra=x.obs_loc.ra if x.obs_loc is not None else None,
                    dec=x.obs_loc.dec if x.obs_loc is not None else None,
                ))

        # 如果所有片段均被判断为负例, 这抽取出所有片段的分类概率的最大值, 作为这个文件的分类概率, 进行记录.
        if not is_positive:
            chunk_id, x = max(enumerate(xs), key=lambda z: z[1].cls_prob)
            assert not x.is_positive()

            records[chunk_id].append(cls(
                id=x.id,
                prob=x.cls_prob,
                label=0,
                dm=None,
                dm_err=None,
                toa=None,
                toa_err=None,
                dm_net=None,
                cnt_net=x.count_pulses(),
                model=x.model,
                completed_at=datetime.now(),
                mjd=x.obs_time.to_mjd() if x.obs_time is not None else None,
                ra=x.obs_loc.ra if x.obs_loc is not None else None,
                dec=x.obs_loc.dec if x.obs_loc is not None else None,
            ))
        return records

    @staticmethod
    def dataframe_schema():
        return {
            'id': pl.String, 'model': pl.String,
            'label': pl.UInt8, 'prob': pl.Float32,
            'dm': pl.Float32, 'dm_err': pl.Float32,
            'toa': pl.Float32, 'toa_err': pl.Float32,
            'dm_net': pl.Float32, 'cnt_net': pl.Array(pl.Float32, 6),
            'mjd': pl.Float32, 'ra': pl.String, 'dec': pl.String,
            'completed_at': pl.String,
            'image': pl.String, 'trace': pl.String,
        }


# 每条输入数据的属性
@dataclass
class DynSpectrumAttributes:
    path: str
    id: str
    cls_label: int | None = None
    dm_label: float | None = None
    toa_label: list[float] = field(default_factory=list)


# 我们对训练的 Transformer Detector 模型的各个子模块进行重组, 使其支持对预处理好的动态谱进行推理.
# 这是因为原始的 Detector 模型是从动态谱中抽取的 clip 序列上进行训练的, 不支持直接对动态谱进行推理.
# 这在构建推理模型时, 使用训练得到的 Detector 模型不够方便. 故定义该类处理这个问题.
@inference_only
class FrbDetector(nn.Module):
    def __init__(self, config: CfgNode):
        super().__init__()
        self.config = config
        self.detector: "Detector" = create_model(config)

        resume_info = get_resume_info(config)
        weight_path = resume_info['model_path']
        basename = os.path.basename(weight_path)
        key = os.path.splitext(basename)[0]
        if key.startswith('best-'):
            key = key[len('best-'):]
        self.name = f"{os.path.dirname(weight_path).rsplit('-', maxsplit=1)[-1]}/{key}"

    def forward(self, x: Tensor | np.ndarray) -> dict[str, Tensor]:
        """
        :param x: 输入的 `x` 为完成预处理图片(Tensor), 形状为 (B, 1, T0, F0).
        其中 B 为输入的 batch 大小, F0 为频率数(图片的宽度), T0 为时间数(图片的高度).
        输入图片的 channel 数为 1 的灰度图, 每个像素的值应该在预处理时被归一化到了 [0, 1] 区间内.
        :return:
        """

        if isinstance(x, np.ndarray):
            x = torch.tensor(x, device=self.config.run.device, dtype=torch.float32)
        else:
            x = x.to(self.config.run.device)

        # 我们期望输入是批量数据(即包含多个实例), 以方便在 GPU 上进行快速 inference. 输入的 Tensor 形状为 (B, 1, T0, F0).
        # 如果输入的维数比预计的少一维, 我们认为是一个实例, 因此添加大小为 1 的 batch 维.
        unsqueezed = False
        if x.ndim == 3:
            unsqueezed = True
            x = x.unsqueeze(0)  # (B=1, 1, T0, F0)

        if x.ndim != 4:
            raise ValueError(f"Expected input tensor must be rank 3 or 4, but got rank {x.ndim}.")

        (cls_logits, dm_value, cnt_logits, prefix_cls_logits, crop_cls_logits,
         crop_seg_logits, patch_cls_logits, seg_logits, coords) = self.detector(x)

        cls_prob = torch.softmax(cls_logits, dim=-1)[..., 1]
        dm_value = dm_value[..., 0]
        cnt_prob = torch.softmax(cnt_logits, dim=-1)
        patch_cls_prob = torch.softmax(patch_cls_logits, dim=1)[:, 1, ...]
        seg_prob = torch.softmax(seg_logits, dim=1)[:, 1, ...]

        if unsqueezed:
            cls_prob = cls_prob.squeeze(0)
            dm_value = dm_value.squeeze(0)
            cnt_prob = cnt_prob.squeeze(0)
            patch_cls_prob = patch_cls_prob.squeeze(0)
            seg_prob = seg_prob.squeeze(0)
            coords = (coords[1].squeeze(0), coords[2].squeeze(0))

        return {
            'cls_prob': cls_prob,
            'dm_value': dm_value,
            'cnt_prob': cnt_prob,
            'patch_cls_prob': patch_cls_prob,
            'seg_prob': seg_prob,
            'coords': coords,
        }

    def infer_dataset(self, dataloader: DataLoader, output_dir: str,
                      num_postprocessor, postprocess_fn, /, *args, **kwargs) -> list[DetectionRecord]:
        """
        对 `dataloader` 中的每条数据，执行推理过程。将推理结果，就地保存于每个输入的 `InferenceTrace` 对象中。
        然后，在由 `num_postprocessor` 个进程组成的进程池组中，运行后处理函数 `postprocess_fn`.
        没个实例的后处理，等价于调用::

            postprocess_fn(x, output_dir, *args, **kwargs)

        该函数会搜集所有后处理函数的输出到一个列表中，并将搜集到的FRB 脉冲信息组织为一个表，输出到指定的 `pulse_table_file` 文件中。
        作为一个非形式的约定，无论具体的 `postprocess_fn` 定义是什么， `postprocess_fn()` 函数的第一个参数必须为神经网络推理的输出
        (一个` InferenceTrace` 对象). 第二个参数必须为一个输出目录。`postprocess_fn()` 函数内部的输出文件均应该输出到该目录中。
        本函数 (`infer_dataset()`）会自动将 `output_dir` 目录作为 `postprocess_fn()` 函数第二个参数的实参。
        :param dataloader: 被推理的数据。
        :param output_dir: 输出的图片以及 traces 文件保存的目录。
        :param num_postprocessor: 后处理进程池的大小。小于等于 0 表示直接在主进程中进行后处理。
        :param postprocess_fn: 后处理函数。
        :param args: 后处理函数额外的位置参数。
        :param kwargs: 后处理函数额外的关键词参数。
        :return: 脉冲表
        :rtype: pl.DataFrame
        """

        logger = get_logger('main.infer')

        records = []
        postprocess_tasks = Queue(num_postprocessor)

        def on_completed(result):
            task = postprocess_tasks.get()
            records.extend(result)
            logger.debug(f"dequeue job-{task}: {len(result)} records collected.")
            postprocess_tasks.task_done()

        def on_error(e):
            task = postprocess_tasks.get()
            logger.error(f"dequeue job-{task}: error occurred when process task this task: {e}")
            postprocess_tasks.task_done()
            raise e

        logger.info(f"Got {len(dataloader)} tasks to process")
        if num_postprocessor > 0:
            ctx = multiprocessing.get_context("forkserver")
            processes = ctx.Pool(num_postprocessor)
            for i, xs in enumerate(dataloader):
                # noinspection PyTypeChecker
                x = self.infer(xs)
                logger.debug(f"enqueue job-{i} for postprocessing")
                postprocess_tasks.put(i, True, timeout=300)
                processes.apply_async(postprocess_fn, args=(i, x, output_dir, *args), kwds=kwargs,
                                      callback=on_completed, error_callback=on_error)
            processes.close()
            processes.join()
            postprocess_tasks.join()
        else:
            for i, xs in enumerate(dataloader):
                # noinspection PyTypeChecker
                x = self.infer(xs)
                logger.debug(f"enqueue job-{i} for postprocessing")
                postprocess_tasks.put(i)
                r = postprocess_fn(i, x, output_dir, *args, **kwargs)
                on_completed(r)

        return records

    def infer(self, data: InferenceTrace | list[InferenceTrace]) -> InferenceTrace | list[InferenceTrace]:
        # 使用 detector 对输入的动态谱数据(这里指包含了动态谱以及中间计算结果的 InferenceTrace 对象) 进行推理,
        # 将推理结果就地存储于该对象中, 并返回该保存推理结果的对象. 如果动态谱过长, 不能在一次推理中完成,
        # 可以事先将动态谱切分为多个片段, 并输入这些片段组成的列表. 注意, 这种情况下, 只有最可能有信号的片段被返回.

        # def compose(*funcs):
        #     # 链式组合多个函数.
        #     def f(z):
        #         for g in funcs:
        #             z = g(z)
        #         return z
        #
        #     return f

        if isinstance(data, InferenceTrace):
            data.model = self.name
            data.model_class = self.config.model.name
            data.init_args = dict(self.config.model.args)
            y = self(data.image)
            device_type = y["cls_prob"].device.type
            y = map_structure(
                # 这里不能使用 compose 组合两个操作, 因为 non_blocking 模式的数据传输, 不能保证数据完成拷贝. 需要显式地调用 synchronize
                # 使用 non_blocking 模式的数据传输, 是为了同时拷贝多个 tensor （实际也不能同时，但是可以节省 kernel launch 的时间）。
                # compose(
                #     lambda z: copy_to_device(z, device='cpu', non_blocking=True),
                #     lambda z: z.numpy() if isinstance(z, torch.Tensor) else z,
                # ),
                lambda z: copy_to_device(z, device='cpu', non_blocking=True),
                struct=y,
                leafs=(torch.Tensor,),
            )
            # torch.cuda.synchronize()  # Make sure the copy to CPU is done.
            synchronize_device(device_type)  # 支持 apple m系列芯片。
            # 完成数据同步后， 可以放心地将数据转换为 numpy ndarray。
            y = map_structure(
                lambda z: z.numpy() if isinstance(z, torch.Tensor) else z,
                struct=y,
                leafs=(torch.Tensor,),
            )

            data.__dict__.update(y)
            return data
        elif isinstance(data, list):
            res = []
            for x in data:
                assert isinstance(x, InferenceTrace)
                res.append(self.infer(x))
            return res
        else:
            raise ValueError(
                f'Unsupported input data type: {type(data)}. Expecting InferenceTrace or list[InferenceTrace]')


class Preprocessor(ABC):
    def __init__(self, cfg):
        self.grid_size = cfg.data.grid_size
        self.patch_size = cfg.data.patch_size
        self.normalizer = Normalizer(
            vmin_threshold=cfg.preprocessor.vmin_threshold,
            vmax_threshold=cfg.preprocessor.vmax_threshold,
            norm_along_time_first=cfg.preprocessor.norm_along_time_first,
            normalize_bg=cfg.preprocessor.normalize_bg,
        )
        self.time_resolution = cfg.preprocessor.time_resolution
        self.freq_resolution = cfg.preprocessor.freq_resolution
        self.chunk_overlap = cfg.preprocessor.chunk_overlap
        self.patch_time_size = cfg.preprocessor.patch_time_size
        self.patch_freq_size = cfg.preprocessor.patch_freq_size
        self.max_time_tokens = cfg.preprocessor.max_time_tokens

    @abstractmethod
    def __call__(self, *args, **kwargs):
        raise NotImplementedError()

    def downsample(self, spec: DynSpectrum) -> DynSpectrum:
        time_factor = self.as_downsample_factor(self.time_resolution / spec.time_step)
        freq_factor = self.as_downsample_factor(self.freq_resolution / spec.freq_step)
        if freq_factor > 1 or time_factor > 1:
            spec = spec.downsample(time_factor, freq_factor, strict=True, copy=False)
        return spec

    def check_input_shape(self, x):
        time_steps, freq_steps = x.shape
        assert time_steps % self.patch_time_size == 0
        assert freq_steps % self.patch_freq_size == 0
        assert time_steps / self.patch_time_size <= self.max_time_tokens

    @staticmethod
    def as_downsample_factor(f, eps=1e-4):
        y = round(f)
        assert y >= 1, 'only downsample is supported for now '
        assert abs(f - y) < abs(eps), 'only support downsample by factor of integers. '
        return y


class FrbFitsPreprocessor(Preprocessor):
    def __call__(self, spec: DynSpectrum) -> list[InferenceTrace]:
        spec = self.downsample(spec)

        # 由于在 A40 显卡上, 显存不足以对整个动态谱一次性地进行推理, 因此对一条动态谱切分为多个片段, 分别进行推理.
        chunks = spec.chunk_along_time(self.patch_time_size * self.max_time_tokens, self.chunk_overlap)
        res = []
        for chunk in chunks:
            r = self.process_one_chunk(chunk)
            # r.x = ori_spec  # 保存原始的动态谱会导致画图的地方逻辑复杂。 暂时先不保存原始动态谱，而保存 downsample 后的数据
            res.append(r)
        return res

    def process_one_chunk(self, chunk: DynSpectrum):
        self.check_input_shape(chunk)
        chunk: DynSpectrum = self.normalizer(chunk)
        img = chunk.data[np.newaxis, ...]
        r = InferenceTrace(
            x=chunk, image=img, obs_time=chunk.observed_time, obs_loc=chunk.observed_loc,
            patch_size=self.patch_size, grid_size=self.grid_size,
        )
        return r


class FrbFilPreprocessor(FrbFitsPreprocessor):
    def __init__(self, cfg):
        super().__init__(cfg)


class FilteredDatasetMixin(ABC):
    @classmethod
    @abstractmethod
    def get_file_id(cls, filepath: str) -> str:
        pass

    @abstractmethod
    def filter_out_processed(self, output_dir: str | None) -> None:
        pass


class ListDatasetForInference(torch.utils.data.Dataset, FilteredDatasetMixin):
    def __init__(self, cfg, files: list[str], file_attributes: list[DynSpectrumAttributes], output_dir: str | None):
        super().__init__()
        self.files = files
        self.file_attributes = file_attributes
        self.filepath_to_id = self.filepath_to_id = dict((fn, attribs.id)
                                                         for fn, attribs in zip(files, file_attributes, strict=True))
        self.predicted_results: list[DetectionRecord] = []

        self.frex_processor = FrbFitsPreprocessor(cfg)
        self.fil_processor = FrbFilPreprocessor(cfg)
        self.merge_polarization_method = cfg.preprocessor.merge_polarization_method
        self.filter_out_processed(output_dir)

        if self.file_attributes is not None:
            assert len(self.file_attributes) == len(self.files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, item) -> list[InferenceTrace]:
        f = self.files[item]
        typ, key = self.get_type_key(f)
        match typ:
            case 'fits':
                x = DynSpectrum.from_observed_fits(f, merge_polarization_method=self.merge_polarization_method)
                x = self.frex_processor(x)
            case 'fil':
                x = DynSpectrum.from_observed_fil(f)
                x = self.fil_processor(x)
            case _:
                raise ValueError(f'Unknown file type: {typ}')

        def attach_labels(y_):
            y_.cls_label = self.file_attributes[item].cls_label
            y_.toa_label = self.file_attributes[item].toa_label
            y_.dm_label = self.file_attributes[item].dm_label
            y_.id = self.file_attributes[item].id

        if self.file_attributes is not None:
            if isinstance(x, list):
                for y in x:
                    attach_labels(y)
            else:
                attach_labels(x)
        return x

    def filter_out_processed(self, output_dir: str | None) -> None:
        if output_dir is None:
            return

        self.files, self.predicted_results, selected = filter_out_predicted(self.files, output_dir, self.get_file_id)
        self.file_attributes = list(itertools.compress(self.file_attributes, selected))
        assert len(self.files) == len(self.file_attributes)

    def get_file_id(self, filepath: str) -> str:
        return self.filepath_to_id[filepath]

    @staticmethod
    @functools.lru_cache
    def get_type_key(f: str):
        file_types = (
            ('fits', '.fits'),
            ('fil', '.fil'),
        )
        key = os.path.basename(f)
        for type_, file_suffix in file_types:
            if key.endswith(file_suffix):
                return type_, key[:-len(file_suffix)]
        return None, key

    @staticmethod
    @functools.lru_cache
    def get_key(f: str):
        _, key = ListDatasetForInference.get_type_key(f)
        return key


class PropagatingThread(threading.Thread):
    def __init__(self, group=None, target=None, name=None,
                 args=(), kwargs=None, *, daemon=None):
        super().__init__(group=group, target=target, name=name, args=args, kwargs=kwargs, daemon=daemon)
        self.__exc = None

    def run(self):
        self.__exc = None
        try:
            super().run()
        except BaseException as e:
            self.__exc = e

    def join(self, timeout=None):
        super().join(timeout)
        if self.__exc:
            raise self.__exc


def postprocess(
        job_id: int,
        xs: InferenceTrace | list[InferenceTrace],
        output_dir: str,
        slim: bool,
        output_image: str,
        output_trace: str,
        enable_terminal: bool,
        fitting_kwargs: dict,
        plot_kwargs: dict,
        imshow_kwargs: dict,
        ve_kwargs: dict,
        max_plot_workers: int,
        max_save_workers: int,
        thresholds: dict,
        timer: callable = None,
        run_gc: bool = False
) -> list[DetectionRecord]:
    """
    对每一次预测单元进行后处理. 一个预测单元通常为一个 fits 文件. 模型会将一个 fits 文件分割为多个片段进行推理.
    因而推理后通常得到一个 InferenceTrace 对象组成的列表. 这个列表对应于原始输入的 fits 文件的预测结果.
    我们需要从这些 InferenceTrace 对象中, 抽取出所以检测到的脉冲. 如果所有片段都没有检测到脉冲, 也应该在最终的记录表中添加一条负例的记录.

    :param job_id: 后处理任务的 ID. 用于日志记录时区分不同后处理任务. 方便 debug
    :param xs: InferenceTrace 对象或者 InferenceTrace 对象列表. 表示了一个预测单元的推理结果.
    :param output_dir: 绘图以及 InferenceTrace 对象的保存路径
    :param slim: 保存 InferenceTrace 对象前, 是否先进行瘦身, 以减小存储. 瘦身后的对象不能再进行神经网络推理,
      但是保留了所有预测标签, 并支持绘图.
    :param output_image: 需要输出图像的片段类型, 从 'all', 'positive', 'probably', 'none' 等值中选择.
    :param output_trace: 需要预测详细结果片段类型, 从 'all', 'positive', 'probably', 'none' 等值中选择.
    :param enable_terminal: 是否将输出的图片打印到终端. 仅支持 Wezterm 和 iTerm2.
    :param fitting_kwargs: 拟合 toa, dm 等参数时, 使用的超参数;
    :param plot_kwargs: 绘图参数;
    :param imshow_kwargs: 在终端打印图像的参数;
    :param ve_kwargs: 绘制观测动态谱时, 调用的视觉增强器的参数;
    :param max_plot_workers: 最多使用这么多个线程作图;
    :param max_save_workers: 最多使用这么多个线程同时保存结果;
    :param thresholds: 为预测的概率值设置的阈值
    :param timer: 打印计时信息的 callable 对象.
    :param run_gc: 是否手动运行 gc. 建议运行批量任务时开启, 以避免内存持续增长.
    :return: 预测结果列表.
    """
    def no_op(_):
        pass

    if timer is None:
        timer = no_op

    if isinstance(xs, InferenceTrace):
        xs = [xs]
        if output_image == 'probably':
            output_image = 'all'
        if output_trace == 'probably':
            output_trace = 'all'

    logger = get_logger('main.post')
    logger.debug(f"job-{job_id}: start physical parameter extraction")
    for chunk_id, y in enumerate(xs):
        y.apply_threshold(**thresholds)
        if y.is_positive():
            logger.info(f"Start physical parameter estimation for {y.id} ({chunk_id})")
            y.extract_physical_parameters(**fitting_kwargs)
            logger.info(f"Physical parameter estimation for {y.id} ({chunk_id}) finished")
    records = DetectionRecord.from_inference_unit(xs)
    timer('physical parameter extraction')
    logger.debug(f"job-{job_id}: end physical parameter extraction")

    positive_mask = None
    probably_mask = None
    if output_trace == 'probably' or output_image == 'probably':
        probs = np.array([x.cls_prob for x in xs], dtype=np.float32)
        positive_mask = np.greater(probs, 0.5)
        if np.count_nonzero(positive_mask) == 0:
            probably_mask = np.zeros(len(xs), dtype=np.bool_)
            idx = np.argmax(probs)
            probably_mask[idx] = True
        else:
            probably_mask = positive_mask
    elif output_trace == 'positive' or output_image == 'positive':
        positive_mask = np.array([x.is_positive() for x in xs], dtype=np.bool_)

    def get_selected(xs_: list[InferenceTrace], category: str) -> Iterable[tuple[int, InferenceTrace]]:
        match category:
            case 'all':
                selected_ = enumerate(xs_)
            case 'positive':
                assert positive_mask is not None
                selected_ = itertools.compress(enumerate(xs_), positive_mask)
            case 'probably':
                assert probably_mask is not None
                selected_ = itertools.compress(enumerate(xs_), probably_mask)
            case 'none':
                selected_ = enumerate([])
            case _:
                raise ValueError(f'Unknown category: {category}')
        return selected_

    if enable_terminal:
        print_to_terminal_lock = threading.Lock()
    else:
        print_to_terminal_lock = None

    plot_lock = Semaphore(max_plot_workers)

    def plot_process(trace, chunk_id):
        plot_lock.acquire()

        fig = None
        try:
            fig = trace.plot(**plot_kwargs)
            if print_to_terminal_lock is not None:
                print_to_terminal_lock.acquire()
                imshow_kwargs.update(filename=trace.id)
                imshow(fig, **imshow_kwargs)
                print_to_terminal_lock.release()

            rel_image_path = f"{trace.id}-chk{chunk_id}.png"
            output_image_path = os.path.join(output_dir, rel_image_path)
            os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
            with open(output_image_path, 'wb') as fp:
                fig.savefig(fp, format='png')
                logger.info(f"figure saved to {output_image_path!r}")
                for r in records[chunk_id]:
                    r.image = rel_image_path
        finally:
            if fig:
                plt.close(fig)
            plot_lock.release()

    save_lock = Semaphore(max_save_workers)

    def save_process(trace, chunk_id):
        rel_trace_path = f"{trace.id}-chk{chunk_id}.h5"
        output_trace_path = os.path.join(output_dir, rel_trace_path)

        save_lock.acquire()

        try:
            os.makedirs(os.path.dirname(output_trace_path), exist_ok=True)
            trace.save_hdf5(output_trace_path)
        finally:
            save_lock.release()

        logger.info(f"details inference result saved to {output_trace_path!r}")
        for r in records[chunk_id]:
            r.trace = rel_trace_path

    ve = VisualEnhancement(**ve_kwargs)
    # 一个小的优化, 避免普遍情况下 slim 被执行两次
    if slim and probably_mask is not None:
        xs = [x_.slim(ve) if m_ else x_ for x_, m_ in zip(xs, probably_mask)]

    # 保存和绘图都涉及 IO 操作，我们在单独的线程中执行这些操作，应该可以实现加速效果。
    # 保存预测的详细结果
    selected = get_selected(xs, output_trace)
    threads = []  # 对每个要绘图的片段, 分别创建一个线程来具体执行.
    for chunk, y in selected:
        if slim:
            y = y.slim(ve)
        t = PropagatingThread(name=f'chk{chunk}-saver', target=save_process, args=(y, chunk))
        t.start()
        threads.append(t)
    num_saved_chunk = len(threads)
    logger.debug(f"job-{job_id}: created {num_saved_chunk} threads for trace file saving")

    selected = get_selected(xs, output_image)
    for chunk, y in selected:
        y = y.slim(ve)  # 画图前, 始终对数据进行瘦身
        t = PropagatingThread(name=f'chk{chunk}-plotter', target=plot_process, args=(y, chunk))
        t.start()
        threads.append(t)

    logger.debug(f"job-{job_id}: created {len(threads) - num_saved_chunk} threads for figure saving")

    logger.debug(f"job-{job_id}: start saving traces")
    # noinspection PyTypeChecker
    for i, t in enumerate(threads, start=1):
        t.join()
        if i == num_saved_chunk:
            timer('traces saving')
            logger.debug(f"job-{job_id}: start saving figures")
    timer('plotting')

    # 必须等到 save_process 和 plot_process 都完成之后, 才保存结果, 否则保存的 trace 和 image 字段可能为 null
    results = [item for row in records for item in row]
    # noinspection PyTypeChecker
    result_dicts = [asdict(z) for z in results]

    if results:
        output_path = os.path.join(output_dir, f"{results[0].id}-records.json")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf8') as fp_:
            # noinspection PyTypeChecker
            json.dump(result_dicts, fp_, default=write_json_object)
            logger.info(f"detection records saved to {output_path!r}")

    del xs, selected, threads
    if run_gc:
        logger.debug(f"job-{job_id}: garbage collection")
        gc.collect()
    return results


# def get_input_id_attributes(input_id: str) -> DynSpectrumAttributes:
#     return DynSpectrumAttributes(get_file_path_by_id(input_id), input_id)


def make_input_file_ids(inputs: list[str], num_strips: int = None) -> list[str]:
    def collect_file_ids(id_candidates, id_counts: dict[str, int]):
        r = []
        used = defaultdict(int)
        for _id in id_candidates:
            cnt = id_counts.get(_id, 0)
            if cnt > 1:
                j = used[_id]
                used[_id] += 1
                _id = f"{_id}-{j:03d}"
            r.append(_id)
        return r

    if num_strips is None:
        if len(inputs) > 1:
            fn_counts = defaultdict(int)
            id_basenames = []
            for x in inputs:
                id_ = os.path.basename(x)
                id_basenames.append(id_)
                fn_counts[id_] += 1
            file_ids = collect_file_ids(id_basenames, fn_counts)
        else:
            file_ids = [os.path.basename(inputs[0])]
    else:
        fn_counts = defaultdict(int)
        id_basenames = []
        for x in inputs:
            components = Path(x).parts
            n = min(num_strips, len(components) - 1)
            id_components = components[n:]
            id_ = os.path.join(*id_components)  # noqa
            id_basenames.append(id_)
            fn_counts[id_] += 1
        file_ids = collect_file_ids(id_basenames, fn_counts)
    return file_ids


def make_output_file_path(
        output_dir: str,
        path: str | None,
        run_location: Literal['local', 'zj-cloud'],
        num_strips: int = None
) -> str | None:
    if run_location == 'zj-cloud' and path is not None:
        if num_strips is not None:
            components = Path(output_dir).parts
            components = components[num_strips:]
            if len(components) > 0:
                path = os.path.join(*components, path)  # noqa
        return str(path)
    else:
        return path


def filter_out_predicted(
        files: list[str],
        output_dir: str | None,
        get_file_id: Callable[[str], str]
) -> tuple[list[str], list[DetectionRecord], list[bool]]:
    unseen = []
    predicted_results = []
    selected = []
    for f in files:
        expected_json_path = os.path.join(output_dir, f"{get_file_id(f)}-records.json")
        # noinspection PyBroadException
        try:
            partial_results = []
            with open(expected_json_path, 'rt', encoding='utf8') as fp:  # 文件不存在时，会抛出异常
                data = json.load(fp)  # 非法 json 文件, 会抛出异常
                if not isinstance(data, list):  # 不是期望的 list, 抛出异常
                    raise ValueError("expecting a list")

                # 当且仅当一个文件中的所有记录都正常时, 才认为该文件被正确预测过, 否则都应该加入重新预测的文件列表中.
                for x in data:
                    # noinspection PyUnresolvedReferences
                    r = DetectionRecord.from_dict(x)  # 不能反序列化为 DetectionRecord, 抛出异常
                    partial_results.append(r)

            # 以上所有流程都正常, 则说明该文件被正确处理过了, 将其排除, 并将之前预测结果搜集起来.
            selected.append(False)
            predicted_results.extend(partial_results)
        except Exception:  # 所有以上异常, 均说明该文件需要重新处理
            selected.append(True)
            unseen.append(f)

    return unseen, predicted_results, selected


def identity(x):
    return x


def main():
    start_time = perf_counter()
    prev_time = start_time  # noqa
    elapsed_time_summary = {}

    parser = argparse.ArgumentParser(description="SwinYNet FRB/PSR Detector")
    parser.add_argument('--fresh-run', action="store_true",
                               help='fresh run, ignore the predicted result in previous runs.')
    # 配置文件相关选项
    parser.add_argument('-c', '--config', required=True, type=str, action='append', help='The config file path.')
    parser.add_argument('-x', '--override', nargs='+', action='append', default=[],
                               help='override a single config field. '
                                    f'e.g.: {sys.argv[0]} -x run.num_preprocessor=4 -x run.num_postprocessor=2')
    # 输出相关选项
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('-o', '--output', default=None, help='records manifest file to store the detected FRB pulses. ')
    # 下面这个选项仅仅是为了适配平台部署(因为平台方不愿意修改代码). 该选项相当于自动设置 --output-type=jsonl
    group.add_argument("--result-json-path", "--result_json_path", "--result-jsonl-path", "--result_jsonl_path",
                       dest='result_jsonl_path', default=None, help='jsonl file to store the detected FRB pulses.')
    parser.add_argument('--output-path', '--output_path', dest='output_path', default=None,
                               help='output directory to store extra files like images and prediction files.')
    parser.add_argument('-O', '--output-traces', default='positive',
                               choices=['all', 'probably', 'positive', 'none'],
                               help='output the predictions for the given subset')
    parser.add_argument('--slim', action='store_true', help='output slim version of the prediction results')
    parser.add_argument('-I', '--output-images', default='positive',
                               choices=['all', 'probably', 'positive', 'none'],
                               help='output the images for the given subset')
    parser.add_argument('-t', '--output-type', type=str, default='auto',
                               choices=['auto', 'json', 'csv', 'parquet', 'jsonl'],
                               help='type of the output manifest file')
    parser.add_argument('--output-mode', type=str, default='overwrite', choices=['overwrite', 'append'],
                               help='overwrite the existing manifest file or append it')
    parser.add_argument('--out-path-strip', default=None, type=int,
                               help='if given, the number of path components to remove from the output directory '
                                    'to construct the output path')
    parser.add_argument('--src-path-strip', default=None, type=int,
                               help='if given, the number of path components to remove from the input file paths '
                                    'to construct the id. ')
    parser.add_argument('--run-location', default='local', choices=['local', 'zj-cloud'],
                               help='running mode. if in "zj-cloud", modify the output paths as requires. '
                                    'only support jsonl output type.')

    group = parser.add_mutually_exclusive_group(required=True)
    #  输入: 除了指定数据集进行推理, 还支持 id 列表, 输入文件列表, 以及输入文件的根目录.
    group.add_argument('--id', type=str, nargs='+', default=None, help='ids of the input dynamic spectra.')
    # --input_files 选项是部署平台的要求.
    group.add_argument('-i', '--input', '--input_files', '--input-files', dest='input',
                       type=str, nargs='+', default=None, help='input paths of the dynamic spectra.')
    group.add_argument('-p', '--dir', type=str, default=None, help='input dir of the fits files.')

    parser.add_argument('-T', '--enable-terminal', dest='enable_terminal', action='store_true',
                        help='enable terminal output of images. ')
    parser.add_argument('--shuffle',  action='store_true',
                        help="shuffle dataset before running inference. Sometimes reduce memory peak. ")

    args = parser.parse_args()

    if args.result_jsonl_path is not None:
        if args.output_type not in ('jsonl', 'auto'):
            parser.error(f"passed in --result-json-path arguments, expecting jsonl/auto format, got {args.output_type}")
        args.output_type = 'jsonl'

        # 实际上是 jsonl 格式, 但是平台统一使用 json 后缀.
        if not args.result_jsonl_path.endswith('.json') or not args.result_jsonl_path.endswith('.jsonl'):
            result_jsonl_path = f"{args.result_jsonl_path}.json"
        else:
            result_jsonl_path = args.result_jsonl_path
        args.output = result_jsonl_path
    output_dir = os.path.dirname(args.output) if args.output_path is None else args.output_path
    history_out_dir = None if args.fresh_run else output_dir

    os.makedirs(output_dir, exist_ok=True)
    if args.output_path is not None:
        os.makedirs(args.output_path, exist_ok=True)

    logger = get_logger('main')

    term_prog = os.environ.get("TERM_PROGRAM", '').lower()
    if args.enable_terminal and term_prog not in ('wezterm', 'iterm2.app', 'iterm.app'):
        logger.warning("Terminal output is enabled, but the terminal program is not supported. "
                       "Disabling terminal output of images.")
        args.enable_terminal = False

    def report_elapsed_time(stage_: str):
        now = perf_counter()
        nonlocal prev_time
        elapsed_ = now - prev_time
        elapsed_time_summary[stage_] = elapsed_
        logger.info(f"{stage_} finished in {elapsed_:.2f}s. Total runtime: {now - start_time:.2f}s")
        prev_time = now

    cfg = get_config(args.config, args.override)
    print("=" * 20, "Configuration", "=" * 20)
    print(cfg)
    print('=' * (40 + len("Configuration") + 2))
    report_elapsed_time('cli & configuration parsing')

    detector = FrbDetector(cfg)
    # if args.model_name is not None:
    #     detector.name = args.model_name
    report_elapsed_time('model creation')

    # 分析输入参数, 并创建用于推理的数据集
    match args.input, args.dir:
        case inputs, None:
            file_ids = make_input_file_ids(inputs, args.src_path_strip)
            file_attributes = [DynSpectrumAttributes(path, input_id) for path, input_id in
                               zip(inputs, file_ids)]
            dataset = ListDatasetForInference(cfg, inputs, file_attributes, history_out_dir)
        case None, dir_:
            dir_p = Path(dir_)
            if not dir_p.is_dir():
                raise ValueError(f"{dir_} is not a directory")
            file_list = []
            for pat in ("*.fits", "*.fil", "*-spec.msgpack.gz", "*.msgpack.gz"):
                file_list.extend(glob.glob((dir_p / "**" / pat).as_posix(), recursive=True))
            file_ids = make_input_file_ids(file_list, args.src_path_strip or len(dir_p.parts))
            file_attributes = [DynSpectrumAttributes(path, input_id) for path, input_id in
                               zip(file_list, file_ids)]
            dataset = ListDatasetForInference(cfg, file_list, file_attributes, history_out_dir)
        case _:
            raise ValueError("invalid input arguments")

    report_elapsed_time('dataset creation')
    history_predictions = dataset.predicted_results
    if (hs := len(history_predictions)) > 0 and args.output_mode == 'append':
        warnings.warn(
            f"Detected {hs} pulses from history predictions. They are always appended to "
            f"the new predictions before saving. Note when ``output_mode`` is 'append', "
            f"this could resulting duplicated records in the final manifest file. "
        )

    num_workers = cfg.run.num_preprocessor or 0
    num_prefetch = cfg.run.prefetch_pool_size
    num_workers = num_workers if len(dataset) > cfg.run.worker_threshold else 0
    num_workers = min(num_workers, len(dataset))
    num_prefetch = num_prefetch if num_workers > 0 else None
    num_prefetch = min(num_prefetch, len(dataset)) if num_prefetch is not None else None
    dataloader = DataLoader(
        dataset, batch_size=None, shuffle=args.shuffle, num_workers=num_workers, prefetch_factor=num_prefetch)
    report_elapsed_time('dataloader creation')

    def final_timing_report():
        print("Time consuming statistics: ")
        for stage, elapsed in elapsed_time_summary.items():
            print(f"  - {stage}: {elapsed:.2f}s")
        print(f'  - TOTAL: {perf_counter() - start_time:.2f}s')

    postprocess_kwargs = dict(
        slim=args.slim, output_image=args.output_images, output_trace=args.output_traces,
        enable_terminal=args.enable_terminal, plot_kwargs=cfg.postprocessor.plot,
        imshow_kwargs=cfg.postprocessor.imshow, ve_kwargs=cfg.postprocessor.ve,
        fitting_kwargs=cfg.postprocessor.fitting, max_plot_workers=cfg.postprocessor.max_plot_workers,
        max_save_workers=cfg.postprocessor.max_save_workers, thresholds=cfg.postprocessor.thresholds,
    )

    if (ds_size := len(dataset)) > 1:
        post_workers = min(cfg.run.num_postprocessor, len(dataset))
        records = detector.infer_dataset(dataloader, output_dir, post_workers, postprocess,
                                         **postprocess_kwargs, run_gc=True)
    elif ds_size == 0:
        records = []
    else:
        x = next(iter(dataloader))
        report_elapsed_time('loading & preprocessing')

        x = detector.infer(x)
        report_elapsed_time('ANN inference')
        torch.cuda.empty_cache()
        records = postprocess(0, x, output_dir, **postprocess_kwargs, timer=report_elapsed_time)

    records.extend(history_predictions)
    records = [asdict(z) for z in records]  # noqa

    if len(records) == 0:
        warnings.warn("Zero sized prediction result. This indicates a bug in the code.")
        final_timing_report()
        return

    if args.output_type == 'auto':
        _, ext = os.path.splitext(args.output)
        args.output_type = ext.lstrip('.').lower()

    if args.output_type == 'csv':
        df = pl.DataFrame(records, orient='row', schema_overrides=DetectionRecord.dataframe_schema())
        if os.path.exists(args.output) and args.output_mode == 'append':
            if os.stat(args.output).st_size > 0:  # 如果文件非空. 有该分支, 是因为需要确定是否需要写 csv 文件的 header.
                with open(args.output, 'a') as fp:
                    df.write_csv(fp, include_header=False)
            else:
                df.write_csv(args.output)
        else:
            df.write_csv(args.output)
    elif args.output_type == 'parquet':
        df = pl.DataFrame(records, orient='row', schema_overrides=DetectionRecord.dataframe_schema())
        if os.path.exists(args.output) and args.output_mode == 'append' and os.stat(args.output).st_size > 0:
            old_df = pl.read_parquet(args.output)
            df = pl.concat([old_df, df])
        df.write_parquet(args.output)
    elif args.output_type == 'json':
        if os.path.exists(args.output) and args.output_mode == 'append' and os.stat(args.output).st_size > 0:
            with open(args.output, 'rt', encoding='utf-8') as fp:
                old_records = json.load(fp)
            records.extend(old_records)
        with open(args.output, 'wt', encoding='utf-8') as fp:
            json.dump(records, fp, default=write_json_object)  # noqa
    elif args.output_type == 'jsonl':
        open_mode = 'at' if args.output_mode == 'append' else 'wt'
        with open(args.output, open_mode, encoding='utf-8') as fp:
            # dirty code: 在之江进行部署时, 需要的字段.
            if args.run_location == 'zj-cloud':
                new_records = []
                for record in records:
                    if record.get('label', 0) == 0:
                        continue
                    record['source_file_path'] = record.pop('id', None)
                    record['img'] = make_output_file_path(output_dir, record.pop('image', None),
                                                          args.run_location, args.out_path_strip)
                    record['trace'] = make_output_file_path(output_dir, record.pop('trace', None),
                                                            args.run_location, args.out_path_strip)
                    new_records.append(record)
                records = new_records
            s = json.dumps(records, default=str)
            fp.writelines([s, '\n'])
    else:
        warnings.warn("Unknown output type. Default to jsonl. ")
        with open(args.output, 'at' if args.output_mode == 'append' else 'wt', encoding='utf-8') as fp:
            s = json.dumps(records, default=str)
            fp.writelines([s, '\n'])
    logger.info(f"predicted pulse results are saved to {args.output}")
    final_timing_report()


def write_json_object(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def get_config(conf_files: list[str], override_kv_pairs: list[str] = None):
    cfg = CfgNode()
    cfg.run = CfgNode()
    cfg.run.device = "cuda:0"
    cfg.run.gpus = 1
    cfg.run.id = 'tmp-not-exist'
    cfg.run.num_preprocessor = None
    cfg.run.num_postprocessor = None
    cfg.run.prefetch_pool_size = None
    cfg.run.worker_threshold = 4

    cfg.data = CfgNode(init_dict=dict(
        grid_size=[80, 32],
        patch_size=[96, 64],
    ))
    cfg.model = CfgNode(init_dict=dict(
        name='SwinUnetrDetector',
        model_save_subdir='',
        pretrained_path='pretrained_path',
    ))
    cfg.model.args = CfgNode(new_allowed=True)

    cfg.preprocessor = CfgNode(init_dict=dict(
        vmin_threshold=0.2,
        vmax_threshold=0.95,
        min_signal=0.4,
        positive_cls_threshold=0.25,
        positive_crop_threshold=0.25,
        positive_seg_threshold=0.5,
        norm_along_time_first=True,
        normalize_bg=False,
        chunk_overlap=0.3,
        patch_time_size=64,
        patch_freq_size=64,
        max_time_tokens=120,
        time_resolution=1.96608e-4,
        freq_resolution=0.24414062,
        merge_polarization_method='scaled-mean'
    ))

    cfg.postprocessor = CfgNode()
    cfg.postprocessor.max_plot_workers = 4
    cfg.postprocessor.max_save_workers = 4

    cfg.postprocessor.thresholds = CfgNode(init_dict=dict(
        cls_prob=0.5, seg_prob=0.5, patch_cls_prob=0.5,
    ))

    cfg.postprocessor.ve = CfgNode()
    cfg.postprocessor.ve.normalizer_kwargs = CfgNode(init_dict=dict(
        vmin_threshold=0.2,
        vmax_threshold=0.95,
        norm_along_time_first=True,
        disable=False,
    ))
    cfg.postprocessor.ve.downsample_factor = (4, 4)

    cfg.postprocessor.plot = CfgNode(init_dict=dict(
        dpi=None,
        vertical_margin=None,
        horizontal_margin=None,
        min_fig_height=None,
        min_fig_width=None,
        text_axes_height_ratio=0.3,
        xlabel="Time (s)",
        ylabel="Frequency (MHz)",
        title=None,
    ))
    cfg.postprocessor.imshow = CfgNode(init_dict=dict(
        width='auto',
        height='auto',
        preserve_aspect_ratio=True,
    ))
    cfg.postprocessor.fitting = CfgNode(init_dict=dict(
        pixel_threshold=0.5,
        max_fit_cond=1e10,
        min_dm_val=0.5,
        dm_max_err=30,
        toa_max_err=0.1,
        min_signal_time_span=0.02,
        min_signal_freq_span=30.0,
        min_fit_points=800,
        max_num_pulses=12,
        max_num_fit_trials=30,
    ))

    for conf_file in conf_files:
        cfg.merge_from_file(conf_file)
    kv_pairs = extract_key_value_pairs(override_kv_pairs)
    cfg.merge_from_list(kv_pairs)

    return cfg


if __name__ == '__main__':
    main()
