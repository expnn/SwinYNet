# -*- coding: utf-8 -*-
import re
import io
import json
import os
import torch
import csv
import sys
import types
import numbers
import logging
import importlib
import numpy as np
from num2tex import num2tex
from typing import Collection, Any, Iterable, Optional, TYPE_CHECKING
import torch.distributed as dist
from itertools import zip_longest
import wandb
from pprint import pprint
import random
import functools
import matplotlib.pyplot as plt
from matplotlib import transforms
from matplotlib.figure import Figure
from base64 import standard_b64encode


if TYPE_CHECKING:
    import zarr

from frbd.config import CfgNode, convert_to_dict, project_name
from frbd.config import CACHE_DIR


__ALL_LOGGERS = {}
__PREFIX_DOTS_PAT = re.compile(r'^\.+')


class Formatter(logging.Formatter):
    debug_fmt = logging.Formatter(
        "[%(asctime)s %(levelname)s %(name)s %(pathname)s:%(lineno)d]: %(message)s [From %(processName)s/%(threadName)s]")

    def __init__(self, fmt="[%(asctime)s %(levelname)s %(name)s]: %(message)s [From %(processName)s/%(threadName)s]"):
        super().__init__(fmt)

    def format(self, record):
        if record.levelno == logging.DEBUG:
            result = self.debug_fmt.format(record)
        else:
            # Call the original formatter class to do the grunt work
            result = logging.Formatter.format(self, record)
        return result


def group(n, iterable, fillvalue=None):
    args = [iter(iterable)] * n
    return zip_longest(*args, fillvalue=fillvalue)


def setup(config: CfgNode):
    rank = 0
    if config.run.gpus > 1:
        dist.init_process_group(**config.dist)
        rank = dist.get_rank()

    if config.run.device_type == 'cuda':
        # see https://discuss.pytorch.org/t/extra-10gb-memory-on-gpu-0-in-ddp-tutorial/118113
        torch.cuda.set_device(config.run.device)
        torch.cuda.empty_cache()
    elif config.run.device_type == 'mps':
        torch.mps.empty_cache()

    seed_str = config.run.seed
    part_len = len(seed_str) // 4
    if len(seed_str) % 4 != 0:
        part_len += 1
    parts = list(map(lambda x: ''.join(x), group(part_len, seed_str, '')))

    random.seed(hash(parts[0]) % 2 ** 32)
    np.random.seed(hash(parts[1]) % 2 ** 32)
    torch.manual_seed(hash(parts[2]) % 2 ** 32)
    torch.cuda.manual_seed_all(hash(parts[3]) % 2 ** 32)

    get_logger(project_name())

    if config.wandb.enabled:
        if (config.run.gpus > 1 and rank == 0) or config.run.gpus <= 1:
            cfg_dict = convert_to_dict(config)
            cfg_dict.pop('dist', None)
            cfg_dict.pop('wandb', None)
            kwargs = dict(**config.wandb.args)
            kwargs['id'] = kwargs.get('id', None) or config.run.id
            kwargs['resume'] = kwargs.get('resume', None) or 'allow'
            wandb.init(config=cfg_dict, **kwargs)


def cleanup(config: CfgNode):
    logging.shutdown()

    rank = 0
    if config.run.gpus > 1:
        rank = dist.get_rank()

    if config.wandb.enabled:
        if (config.run.gpus > 1 and rank == 0) or config.run.gpus <= 1:
            wandb.finish()

    if config.run.gpus > 1:
        dist.destroy_process_group()


def get_resume_info(config: CfgNode):
    pretrained_path = get_clean_path(config.model.pretrained_path)
    if pretrained_path:
        pretrained_path = os.path.join(CACHE_DIR, config.model.model_save_subdir, pretrained_path)
        if os.path.isdir(pretrained_path):
            ckpt_type = getattr(config.model, 'default_ckpt_type', 'best')
            if ckpt_type == 'best':
                summary_path = os.path.join(pretrained_path, 'best-info.json')    # noqa
            else:
                summary_path = os.path.join(pretrained_path, 'resume-data.json')  # noqa

            with open(summary_path, 'rt', encoding='utf8') as fp:
                summary = json.load(fp)
                pretrained_path = os.path.join(pretrained_path, os.path.basename(summary['model_path']))  # noqa

        if pretrained_path.endswith('.pt'):  # for compatibility with older version config files.
            pretrained_path = pretrained_path[:-3]
        meta_path = pretrained_path + '-meta.json'
        # print(f"meta_path: {meta_path}")
        with open(meta_path, "rt", encoding='utf8') as fp:
            meta = json.load(fp)
            step = meta['step']

        return {
            'id': config.run.id,
            'model_path': pretrained_path + '.pt',
            'optimizer_path': pretrained_path + '-optimizer.pt',
            'meta_path': meta_path,
            'step': step,
        }

    if config.wandb.enabled and hasattr(wandb.run, 'resumed') and wandb.run.resumed:
        fp = wandb.restore("resume-data.json")
        data = json.load(fp)
        fp.close()
        pretrained_root = str(os.path.join(CACHE_DIR, config.model.model_save_subdir))
        return {
            'id': config.run.id,
            'model_path': os.path.join(pretrained_root, data['model_path'] + '.pt'),
            'optimizer_path': os.path.join(pretrained_root, data['model_path'] + '-optimizer.pt'),
            'meta_path': os.path.join(pretrained_root, data['model_path'] + '-meta.json'),
            'step': data['step'],
        }
    return None


def get_logger(name, level=logging.INFO):
    global __ALL_LOGGERS
    logging_level_mapping = {
        'info': logging.INFO,
        'debug': logging.DEBUG,
        'warning': logging.WARNING,
        'error': logging.ERROR,
        'critical': logging.CRITICAL,
        'fatal': logging.FATAL,
        'INFO': logging.INFO,
        'DEBUG': logging.DEBUG,
        'WARNING': logging.WARNING,
        'ERROR': logging.ERROR,
        'CRITICAL': logging.CRITICAL,
        'FATAL': logging.FATAL,
    }

    if name.startswith('.'):
        assert prefix_dots_count(name) == 1, f"bad logger name: {name!r}"
        prj_name = project_name()
        name = f"{prj_name}{name}"

    if name in __ALL_LOGGERS:
        return __ALL_LOGGERS[name]
    if isinstance(level, str):
        level = logging_level_mapping[level]

    logger = logging.getLogger(name)
    logger.setLevel(level=level)
    logger.propagate = False

    hdlr = logging.StreamHandler(sys.stdout)
    hdlr.setFormatter(Formatter())
    logger.addHandler(hdlr)

    __ALL_LOGGERS[name] = logger

    return logger


def flatten_toplevel(dic: dict):
    new_dic = {}
    for k, v in dic.items():
        if isinstance(v, dict):
            for sub_key, sub_val in v.items():
                new_dic[f"{k}_{sub_key}"] = sub_val
        else:
            new_dic[k] = v
    return new_dic


def prefix_dots_count(s):
    m = __PREFIX_DOTS_PAT.match(s)
    return len(m.group(0)) if m else 0


@functools.cache
def import_class(class_name, package=None):
    # 为了使得问题简化, 只允许绝对路径的 import, 形式上是以点开始的路径, 默认是以项目的 source root 开始的绝对路径.
    # 其他路径均默认为绝对路径. 如果 package 未设置, (默认值为 None), 那么, package 默认为项目名.

    if not package or package == '.':
        package = project_name()

    if package.startswith('.'):
        assert prefix_dots_count(package) == 1, f"bad import path: {package!r}"
        package = f"{project_name()}{package}"

    mod_cls = class_name.rsplit('.', maxsplit=1)
    if len(mod_cls) == 2:
        mod, cls = mod_cls
        mod = mod or '.'
    else:
        mod = '.'
        cls = mod_cls[0]

    mod = importlib.import_module(mod, package)  # 经测试, 当mod是绝对路径时, 不会使用 package 的值.
    return getattr(mod, cls)


def create_object_from_config(config: dict, package: Optional[str] = None):
    cls_name = config.get('name')
    cls_kwargs = config.get('args')
    return import_class(cls_name, package)(**cls_kwargs)


def get_clean_path(path):
    if path is None or not isinstance(path, str):
        return None
    return path.strip()


def map_structure(
        fn,
        struct,
        leafs=(str, int, float),
        asis_leafs=(type(None), numbers.Number, types.FunctionType, types.LambdaType, types.BuiltinFunctionType),
        context=None,
        logger=None,
):
    if logger is None:
        class TmpLogger(object):
            pass
        logger = TmpLogger()
        logger.warning = print

    fn_ = fn if context is not None else lambda x, _ctx: fn(x)

    def mapper(x):
        if isinstance(x, asis_leafs):
            return x
        else:
            return fn_(x, context)

    all_leafs = tuple(leafs or ()) + tuple(asis_leafs or ())

    if isinstance(struct, list):
        # if type(struct) not in all_leafs:
        if isinstance(struct, all_leafs):
            return mapper(struct)
        else:
            return [map_structure(fn, x, leafs, asis_leafs, context, logger) for x in struct]
    elif isinstance(struct, tuple):
        # if type(struct) in all_leafs:
        if isinstance(struct, all_leafs):
            return mapper(struct)
        else:
            return tuple(map_structure(fn, x, leafs, asis_leafs, context, logger) for x in struct)
    elif isinstance(struct, dict):
        if isinstance(struct, all_leafs):
            return mapper(struct)
        else:
            tmp = {}
            for k, v in struct.items():
                tmp[k] = map_structure(fn, v, leafs, asis_leafs, context, logger)
            return tmp
    else:
        if not isinstance(struct, all_leafs):
            logger.warning(f"Find type {type(struct)} in structure which is neither one of [dict, list, tuple] "
                           f"nor one of leafs (a.k.a {list(all_leafs)}). Treat it as a leaf as-is")
            return struct
        else:
            return mapper(struct)


def copy_to_device(tensor, device, non_blocking=True):
    if isinstance(tensor, torch.Tensor):
        return tensor.to(device, non_blocking=non_blocking)
    else:
        return torch.tensor(tensor).to(device, non_blocking=non_blocking)


def pretty_show_shape_and_dtypes(data):
    def info(x):
        if isinstance(x, torch.Tensor):
            return f"type: {type(x).__name__}, shape: {x.shape}, dtype: {x.dtype}, device: {x.device}"
        else:
            return f"type: {type(x).__name__}, shape: {x.shape}, dtype: {x.dtype}"

    y = map_structure(
        info, data, leafs=(torch.Tensor, np.ndarray),
        asis_leafs=(float, int, str, type(None), types.FunctionType, types.LambdaType, types.BuiltinFunctionType)
    )
    pprint(y)


def ensure_tuple_rep(tup: Any, dim: int) -> tuple[Any, ...]:
    """
    Returns a copy of `tup` with `dim` values by either shortened or duplicated input.

    Raises:
        ValueError: When ``tup`` is a sequence and ``tup`` length is not ``dim``.

    Examples::

        >>> ensure_tuple_rep(1, 3)
        (1, 1, 1)
        >>> ensure_tuple_rep(None, 3)
        (None, None, None)
        >>> ensure_tuple_rep('test', 3)
        ('test', 'test', 'test')
        >>> ensure_tuple_rep([1, 2, 3], 3)
        (1, 2, 3)
        >>> ensure_tuple_rep(range(3), 3)
        (0, 1, 2)
        >>> ensure_tuple_rep([1, 2], 3)
        ValueError: Sequence must have length 3, got length 2.

    """
    if isinstance(tup, torch.Tensor):
        tup = tup.detach().cpu().numpy()
    if isinstance(tup, np.ndarray):
        tup = tup.tolist()
    if not issequenceiterable(tup):
        return (tup,) * dim
    if len(tup) == dim:
        return tuple(tup)

    raise ValueError(f"Sequence must have length {dim}, got {len(tup)}.")


def issequenceiterable(obj: Any) -> bool:
    """
    Determine if the object is an iterable sequence and is not a string.
    """

    if hasattr(obj, "ndim") and obj.ndim == 0:
        return False  # a 0-d tensor is not iterable
    return isinstance(obj, Iterable) and not isinstance(obj, (str, bytes))


def chunker(seq, size):
    return (seq[pos:pos + size] for pos in range(0, len(seq), size))


def imshow(img, filename=None, width=None, height=None, preserve_aspect_ratio=True):
    """
    :param img: a `bytes`, :obj:`matplotlib.figure.Figure`, or a readable object
        that has the content of the image to be displayed.
    :param filename: The file name to be shown if given.
    :param width: the display width
    :param height: the display height
    :param preserve_aspect_ratio: whether preserve aspect ratio while scaling.
    :return: None
    """
    def get_osc_st():
        term = os.environ.get('TERM', '')
        if term.startswith('screen') or term.startswith('tmux'):
            return b'\033Ptmux;\033\033]', b"\a\033\\"
        else:
            return b"\033]", b"\a"

    # noinspection PyShadowingNames
    def serialize_image(img, filename=None, inline=1, print_filename=None,
                        width=None, height=None, preserve_aspect_ratio=True):
        osc, st = get_osc_st()
        out = [osc, f'1337;File=inline={inline}'.encode('ascii')]
        if filename is not None:
            out.append(f";name={standard_b64encode(filename.encode('utf8'))}".encode('ascii'))

        if width is not None:
            out.append(f";width={width}".encode('ascii'))

        if height is not None:
            out.append(f";height={height}".encode('ascii'))

        if preserve_aspect_ratio is None or preserve_aspect_ratio is True:
            preserve_aspect_ratio = 1
        else:
            preserve_aspect_ratio = int(preserve_aspect_ratio)

        out.append(f";preserveAspectRatio={preserve_aspect_ratio}".encode('ascii'))
        out.append(b':')
        base64contents = standard_b64encode(img)
        out.append(base64contents)
        out.append(st)
        out.append(b'\n')
        print_filename = print_filename and filename is not None
        if print_filename:
            out.append(filename.encode('ascii'))
            out.append(b'\n')
        return b''.join(out)

    if isinstance(img, Figure):
        buf = io.BytesIO()
        img.savefig(buf, format='png')
        buf.seek(0)
        img = buf.read()
    elif hasattr(img, 'read'):
        img = img.read()

    assert isinstance(img, bytes), "img should be bytes, matplotlib.figure.Figure, or a readable object."
    data = serialize_image(img, filename, print_filename=(filename is not None), width=width, height=height,
                           preserve_aspect_ratio=preserve_aspect_ratio)
    sys.stdout.buffer.write(data)
    sys.stdout.flush()


def rainbow_text(ax: plt.Axes, x, y, texts, colors, **kwargs):
    """
    Take a list of strings ``ls`` and colors ``lc`` and place them next to each
    other, with text ls[i] being shown in color lc[i].

    This example shows how to do both vertical and horizontal text, and will
    pass all keyword arguments to plt.text, so you can set the font size,
    family, etc.
    """
    t = ax.transData
    fig = ax.get_figure()

    # horizontal version
    for s, c in zip(texts, colors):
        text = ax.text(x, y, f"{s} ", color=c, transform=t, **kwargs)
        text.draw(fig.canvas.get_renderer())
        ex = text.get_window_extent()
        t = transforms.offset_copy(text._transform, x=ex.width, units='dots')  # noqa

    # # vertical version
    # for s, c in zip(texts, colors):
    #     text = plt.text(x, y, " " + s + " ", color=c, transform=t,
    #                     rotation=90, va='bottom', ha='center', **kw)
    #     text.draw(fig.canvas.get_renderer())
    #     ex = text.get_window_extent()
    #     t = transforms.offset_copy(text._transform, y=ex.height, units='dots')


def synchronize_device(src_device: str, dest_device: str = 'cpu', force: bool = False) -> None:
    """执行 从 src_device 到 dest_device 的数据拷贝后, 需要执行的同步操作.

    :param src_device: 拷贝的 tensor 的源设备
    :param dest_device: 拷贝的 tensor 的目标设备
    :param force: 强制同步
    :return:
    """
    if dest_device == 'cuda' and not force:
        # It is safe to do not call `torch.cuda.synchronize()`, according to this documentation:
        # https://pytorch.org/tutorials/intermediate/pinmem_nonblock.html#:~:text=If%20non_blocking%3DTrue%20%2C%20no%20synchronization,completed%20to%20initiate%20the%20other.
        return

    if dest_device == src_device and not force:
        return

    assert src_device == 'cpu' or dest_device == 'cpu', \
        (f"Currently only support transfer tensor between CPU and other devices. Try to convert {src_device!r} Tensor "
         f"to {dest_device!r} Tensor. ")

    device = src_device if dest_device == 'cpu' else dest_device
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()
    elif device == 'cpu':
        pass
    else:
        raise ValueError(f'unsupported device type: {src_device!r}')


def convert_to_csv_str(row, newline='') -> str:
    """
    :param row: a list or iterable of values to be formatted as a csv line.
    :param newline: if None, no modification to the csv writer's output; if empty string, strip the line ending;
        else, strip and append the given line ending.
    :return: the formatted csv line.
    """
    output = io.StringIO(newline='')
    writer = csv.writer(output, quoting=csv.QUOTE_NONNUMERIC)
    writer.writerow(row)

    if newline is None:
        return output.getvalue()
    else:
        x = output.getvalue().strip()
        if newline == '':
            return x
        else:
            return f"{x}{newline}"


def overrides(*args: dict, keys: Collection[str] | None = None, ignore_none: bool = True) -> dict:
    """将输入的多个 dict 按照顺序进行覆盖式的合并操作.
    排在后面的 dict 具有更高的优先级: 当后一个 dict 中存在相同 key 的时候, 后面的 dict 的值会覆盖前面的 dict 的值.

    :param args: 输入的多个待合并的 dict 值.
    :param keys: 要处理的键值. 如果给定, 则合并时, 仅仅使用这个集合中的键, 其余键被忽略.
    :param ignore_none: 如果为 True, 则如果输入的 dict某个键的对应值为 None, 则忽略这个键, 不进行覆盖改写.
        否则, 按照规则, 将该键值设置为 None.
    :return: 根据优先级覆写后的 dict 值.
    :rtype: dict
    """
    if keys is not None and len(keys) > 8 and not isinstance(keys, set):
        keys = set(keys)  # noqa

    r = {}
    if keys is None:
        for arg in args:
            r.update((k, v) for k, v in arg.items() if v is not None or not ignore_none)
    else:
        for arg in args:
            r.update((k, v) for k, v in arg.items() if k in keys and (v is not None or not ignore_none))
    return r


def linear_norm(x):
    delta = np.max(x) - np.min(x)
    if delta == 0:
        return np.zeros_like(x)
    return (x - np.min(x)) / delta


def repr_tex(val: list[float] | float) -> str:
    if isinstance(val, (list, list, np.ndarray)):
        return f"$[{', '.join(map(lambda x: f'{num2tex(x):.3g}', val))}]$"
    else:
        return f"${num2tex(val):.3g}$"


def create_zarr_store(path: str, read_only: bool = True):
    import os
    from urllib import parse

    import zarr.storage

    uri = parse.urlparse(path)

    if uri.scheme in ("", "file"):
        store = zarr.storage.LocalStore(uri.path, read_only=read_only)
    else:
        oss_schema = "http" if uri.scheme == "oss" else uri.scheme

        if uri.hostname:
            endpoint = f"{oss_schema}://{uri.hostname}"
            if uri.port:
                endpoint += f":{uri.port}"
        else:
            endpoint = os.environ.get(
                "OSS_ENDPOINT",
                "http://oss-cn-hangzhou-zjy-d01-a.res.cloud.zhejianglab.com")
        key = uri.username or os.environ.get("OSS_ACCESS_KEY_ID")
        secret = uri.password or os.environ.get("OSS_ACCESS_KEY_SECRET")
        path = uri.path.lstrip("/")
        store = zarr.storage.FsspecStore.from_url(
            f"s3://{path}",
            read_only=read_only,
            storage_options={
                "endpoint_url": endpoint,
                "key": key,
                "secret": secret,
            }
        )
    return store


def as_factor(f, eps=1e-4):
    y = round(f)
    assert y >= 1, 'only downsample is supported for now '
    assert abs(f - y) < abs(eps), 'only support downsample by factor of integers. '
    return y


def select_chunk(data: "zarr.Array", time_start: int, num_time: int):
    """从读取得到的形如原始 fits 文件中 DATA 的数据中的给定位置抽取给定时间步的数据, 组成一个矩阵.

    从形如 (rows, nsblk, npol, nchan, 1)  的 data 中, 抽取时间从 time_start 开始 num_time 帧数据
    :param data: 形如 (rows, nsblk, npol, nchan, 1) 的 array
    :param time_start: 起始帧编号
    :param num_time: 帧数
    :return: 抽取得到的数据
    """
    rows, nsblk, npol, nchan = data.shape
    time_end = time_start + num_time
    assert time_end <= rows * nsblk and npol == 1

    start_row_idx = time_start // nsblk
    start_col_idx = time_start % nsblk
    end_row_idx = time_end // nsblk
    end_col_idx = time_end % nsblk

    slices = []
    if start_col_idx > 0:
        d = data[start_row_idx:start_row_idx + 1, start_col_idx:]
        t1, t2 = d.shape[:2]
        d = d.reshape((t1 * t2, -1))
        slices.append(d)
        next_row = start_row_idx + 1
    else:
        next_row = start_row_idx

    d = data[next_row:end_row_idx, :]
    t1, t2 = d.shape[:2]
    d = d.reshape((t1 * t2, -1))
    slices.append(d)

    if end_col_idx > 0:
        d = data[end_row_idx:end_row_idx + 1, :end_col_idx]
        t1, t2 = d.shape[:2]
        d = d.reshape((t1 * t2, -1))
        slices.append(d)

    d = np.concatenate(slices, axis=0)
    assert d.shape[0] == num_time
    return d.reshape(num_time, nchan)


def _demo():
    # get_logger('gkai')
    logger = get_logger('.utils', logging.INFO)
    logger.info("info message: %s", logging.INFO)
    logger.debug("debug message: %s", logging.DEBUG)
    logger.warning('warning message: %s', logging.WARNING)
    logger.error('error message: %s', logging.ERROR)

    scheduler = import_class('LinearWarmupCosineAnnealingLR', '.optim')
    print(scheduler.__name__)

    scheduler = import_class('.LinearWarmupCosineAnnealingLR', '.optim')
    print(scheduler.__name__)

    scheduler = import_class('optim.LinearWarmupCosineAnnealingLR', '.')
    print(scheduler.__name__)


if __name__ == '__main__':
    _demo()
