# -*- coding: utf-8 -*-

import numpy as np
from typing import Literal


kdm = 4149.377593360996


def delayed_frequencies(t, t0, f0, dm):
    """计算因为色散导致的信号达到时间的频率.
    https://y0xln57t5wi.feishu.cn/wiki/NPKfw764tikeoVkwFzdcnEoGnIc?from=from_copylink

    :param t: 信号达到的时间
    :param t0: 信号达到的参考时间
    :param f0: 信号达到的参考频率
    :param dm: 色散值
    :return: 输入的到达时间对应的频率. 超出值域部分会被表示为 inf.
    """
    r = 1.0 / (kdm * dm) * (t - t0) + 1.0 / (f0 * f0)
    r = np.where(r > 0, 1.0 / r, np.inf)
    return np.sqrt(r)


def arrive_times(freqs, t0, f0, dm):
    return kdm * dm * (1.0 / (freqs * freqs) - 1.0 / (f0 * f0)) + t0


def scaled_signal_curve(t, toa, dm, alpha, beta, ref_freq):
    t0 = (toa + beta[0]) / alpha[0]
    dm = (dm + beta[1]) / alpha[1]
    return delayed_frequencies(t, t0, ref_freq, dm)


def signal_noise_ratio(ps, pn):
    if ps == 0.0:
        return -np.inf
    if pn == 0.0:
        return np.inf
    return 10.0 * np.log10(ps / pn)


def merge_polarization(data, method: Literal['mean', 'scaled-mean']):
    """
    Merge the two polarization channels into one.
    """

    if method == 'scaled-mean':
        # loop version:
        # scales = []
        # num_block = data.shape[0]
        # for i in range(num_block):
        #     block = data[i]
        #     p0 = block[:, 0]
        #     p1 = block[:, 1]
        #     scales.append(np.mean(p0) / np.mean(p1))

        # vectorized version of the above loop version:
        p0 = data[:, :, 0]  # (num_block, num_time_steps, num_freq)
        p1 = data[:, :, 1]  # (num_block, num_time_steps, num_freq)
        scales = np.mean(p0, axis=(1, 2)) / np.mean(p1, axis=(1, 2))  # (num_blocks, )
        r = (p0 + p1 * scales[:, np.newaxis, np.newaxis]) / 2.0
        r = r.astype(np.float32)
        return r[:, :, np.newaxis]
    else:
        assert method == 'mean'
        return data[:, :, :2].mean(axis=2, keepdims=True).astype(np.float32)
