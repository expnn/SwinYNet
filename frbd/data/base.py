# -*- coding: utf-8 -*-
import os
import h5py
import zarr
import json
import numbers
import pickle
from abc import ABC, abstractmethod
from copy import copy
from typing import Sequence, Self, Union
from torch.utils.data import Dataset
import msgpack
import yaml

from frbd.config import DATA_DIR

try:
    from yaml import CSafeLoader as Loader, CSafeDumper as Dumper
except ImportError:
    from yaml import SafeLoader as Loader, SafeDumper as Dumper

    import warnings

    warnings.warn('Using C version of SafeLoader/SafeDumper is highly recommended. '
                  'But it failed to import them in this system. '
                  'Fallback to use the pure python implementations, which are much more slower.')


class ManifestBasedDataset(Dataset, ABC):
    def __init__(self, manifest: str | os.PathLike | Sequence | None, training: bool | None):
        """更加清单文件, 构建数据集.

        该类的对象初始化后, 拥有如下属性:

        - `training`: bool, 是否为训练集.
        - `files`: list[str], 存放所有文件(绝对)路径的列表.
        - `path`: str, 清单文件所在的目录.

        :param manifest: 清单文件路径. 如果为相对路径, 则该文件相对于 DATA_DIR 常量进行计算. 否则则直接使用.
        :param training: 为训练还是测试构建数据集.
        """
        super().__init__()
        self.training = training

        manifest = [] if manifest is None else manifest
        self.path, self.files = load_manifest(manifest, training)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, item):
        if isinstance(item, slice):
            obj = copy(self)
            obj.files = self.files[item]
            return obj
        assert isinstance(item, numbers.Integral)
        return self.parse_file(self.files[item])

    def __iadd__(self, other: Self):
        if not isinstance(other, self.__class__):
            raise TypeError(f'Cannot do inplace add with class {other.__class__.__name__!r}. ')
        if self.path != other.path:
            raise ValueError(f'Cannot add two datasets with different basedir: '
                             f'one is {self.path!r} and the other is {other.path!r}.')
        match self.training, other.training:
            case True, True:
                self.training = True
            case False, False:
                self.training = False
            case _:
                self.training = None
        self.files += other.files

    @staticmethod
    @abstractmethod
    def parse_file(path: Union[str, bytes, os.PathLike]):
        """
        :param path: file path to parse
        :return: parsed data
        """
        raise NotImplementedError()


class H5ZarrDataset(Dataset, ABC):
    def __init__(
            self, ds_file: str | os.PathLike, training: bool | None,
            manifest: str | list = None, enable_build_pbar: bool = False,
    ):
        # 不能在 __init__ 中打开 h5 文件, 这会与 pytorch 的 dataloader 冲突.
        self.ds_root = None
        self.ds_file = os.path.join(DATA_DIR, ds_file)
        self.training = training
        self.instance_paths = None
        self.manifest = manifest
        self.enable_build_pbar = enable_build_pbar

    def instantiate(self):
        if self.ds_root is None:
            self._open_dataset_file()
        if self.instance_paths is None:
            self._init_instance_paths()

    def __len__(self):
        if self.instance_paths is None:
            self._init_instance_paths()
        return len(self.instance_paths)

    def __getitem__(self, item):
        # 为什么在该函打开文件, 而不在 __init__ 中进行, 可以参见:
        #   0. avoid opening the file and then forking (https://docs.h5py.org/en/stable/mpi.html)
        #   1. https://github.com/mvsjober/pytorch-hdf5?tab=readme-ov-file
        #   2. https://blade6570.github.io/soumyatripathy/hdf5_blog.html#orgc76c0fe
        # 获取首个元素时, 才持久地打开数据文件, 并初始化文件列表. 获取后续元素, 仅仅多两个判断, 不会带来太大开销.
        self.instantiate()

        if isinstance(item, slice):
            obj = copy(self)
            obj.instance_paths = self.instance_paths[item]
            return obj
        assert isinstance(item, numbers.Integral)
        return self.parse_group(self.instance_paths[item])

    def save_manifest(self, manifest_path: str):
        data = {
            'train': [x for x in self.instance_paths if x.lstrip('/').startswith('train')],
            'valid': [x for x in self.instance_paths if x.lstrip('/').startswith('valid')],
        }
        save_manifest(manifest_path, data)

    def close(self):
        if hasattr(self.ds_root, 'close'):
            self.ds_root.close()
        self.ds_root = None

    def _open_dataset_file(self):
        if self.ds_file.endswith('.h5'):
            self.ds_root = h5py.File(self.ds_file, 'r')
        else:
            self.ds_root = zarr.open(self.ds_file, 'r')

    def _init_instance_paths(self):
        if self.manifest is not None:
            _, self.instance_paths = load_manifest(self.manifest, self.training)
        else:
            should_close = False
            if self.ds_root is None:  # 临时打开数据文件
                self._open_dataset_file()
                should_close = True
            self.instance_paths = self.retrieve_instance_paths(self.enable_build_pbar)
            if should_close:
                self.close()

    @abstractmethod
    def parse_group(self, path: Union[str, bytes, os.PathLike]):
        """
        :param path: group path to parse
        :return: parsed data
        """
        raise NotImplementedError()

    @abstractmethod
    def retrieve_instance_paths(self, enable_pbar: bool = False) -> list[str]:
        raise NotImplementedError()

    # 这个设计对大的 HDF5 文件太慢了. 因此要求所有具体的子类都必须实现 retrieve_instance_paths 函数, 列出清单.
    # def _retrieve_instance_paths(self) -> list[str]:
    #     found = []
    #
    #     def findall(path):
    #         if self.instance_prefix.match(path) is not None:
    #             found.append(path)
    #
    #     self.ds_root.visit(findall)
    #     return found


def load_manifest(manifest: str | os.PathLike | Sequence, training: bool = None, raw: bool = False):
    if isinstance(manifest, (str, os.PathLike)):
        manifest = os.path.join(DATA_DIR, manifest)
        manifest_type = manifest.rsplit('.', maxsplit=1)[-1].lower()
        if manifest_type in ('yaml', 'yml'):
            with open(manifest, 'rt', encoding='utf-8') as fp:
                manifest_data = yaml.load(fp, Loader=Loader)
        elif manifest_type == 'json':
            with open(manifest, 'rt', encoding='utf-8') as fp:
                manifest_data = json.load(fp)
        elif manifest_type == 'msgpack':
            with open(manifest, 'rb') as fp:
                manifest_data = msgpack.load(fp)
        elif manifest_type in ('pickle', 'pkl'):
            with open(manifest, 'rb') as fp:
                manifest_data = pickle.load(fp)
        else:
            raise ValueError(f'Unsupported manifest file type: {manifest_type!r}. '
                             f'Supported types are: yaml, json, msgpack, pickle.')
        if raw:
            return manifest_data

        basedir, _ = os.path.split(manifest)
        if os.path.isdir(basedir) and not basedir.endswith(os.path.sep):
            basedir += os.path.sep
        assert basedir.endswith(os.path.sep)

        use_train_part = training or training is None
        use_valid_part = (not training) or training is None

        files = []
        if use_train_part:
            files += [os.path.join(basedir, x) for x in manifest_data['train']]
        if use_valid_part:
            files += [os.path.join(basedir, x) for x in manifest_data['valid']]

        path = basedir
    elif isinstance(manifest, Sequence):
        files = list(manifest)
        path = '/'
    else:
        raise TypeError(f'Unsupported type for manifest argument: {type(manifest)!r}. '
                        f'Supported types are: str, os.PathLike, Sequence.')

    return path, files


def save_manifest(manifest_path: str, manifest_data: dict):
    manifest_path = os.path.join(DATA_DIR, manifest_path)
    manifest_type = manifest_path.rsplit('.', maxsplit=1)[-1].lower()

    if manifest_type in ('yaml', 'yml'):
        with open(manifest_path, 'wt', encoding='utf-8') as fp:
            yaml.dump(manifest_data, fp, Dumper=Dumper)
    elif manifest_type == 'json':
        with open(manifest_path, 'wt', encoding='utf-8') as fp:
            json.dump(manifest_data, fp)
    elif manifest_type == 'msgpack':
        with open(manifest_path, 'wb') as fp:
            msgpack.dump(manifest_data, fp)
    elif manifest_type in ('pickle', 'pkl'):
        with open(manifest_path, 'wb') as fp:
            pickle.dump(manifest_data, fp)
    else:
        raise ValueError(f'Unsupported manifest file type: {manifest_type!r}. '
                         f'Supported types are: yaml, json, msgpack, pickle.')
