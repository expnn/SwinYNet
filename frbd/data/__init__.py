# -*- coding: utf-8 -*cicada
import torch
import numpy as np
from functools import partial
import torch.distributed as dist

from frbd.utils import import_class
from frbd.base.config import CfgNode


def create_dataloader(config: CfgNode, training: bool, **dataset_kwargs):
    dataset = create_dataset(config, training, **dataset_kwargs)

    shuffle = training
    if config.run.gpus > 1:
        sampler_cls = import_class(config.dataloader.sampler.name, '.data')
        sampler_args = dict(shuffle=shuffle)
        sampler_args.update(**config.dataloader.sampler.args)
        sampler = sampler_cls(dataset, **sampler_args)
        shuffle = None
    else:
        sampler = None

    overrides = dict(**config.dataloader.args)
    if "pin_memory" not in overrides:
        overrides["pin_memory"] = True

    if training:
        overrides.update(config.dataloader.train_args)
    else:
        overrides.update(config.dataloader.valid_args)

    if hasattr(dataset, 'collate_fn'):
        overrides['collate_fn'] = dataset.collate_fn

    overrides['worker_init_fn'] = partial(worker_init_fn, worker_type='train' if training else 'valid')

    loader_cls = import_class(config.dataloader.name, '.data')
    dataloader = loader_cls(dataset, sampler=sampler, shuffle=shuffle, **overrides)
    return dataloader


def create_dataset(config: CfgNode, training: bool, **dataset_kwargs):
    kwargs = dict(config.data.args)
    kwargs.update(dataset_kwargs)
    if training:
        cls_name = getattr(config.data, 'train_name', None) or config.data.name
        kwargs.update(config.data.train_args)
    else:
        cls_name = getattr(config.data, 'valid_name', None) or config.data.name
        kwargs.update(config.data.valid_args)
    dataset_cls = import_class(cls_name, '.data')
    dataset = dataset_cls(**kwargs)
    return dataset


# noinspection PyUnusedLocal
def worker_init_fn(worker_id, worker_type: str):
    worker_info = torch.utils.data.get_worker_info()  # noqa
    if worker_info is not None:
        num_workers = worker_info.num_workers
        try:
            rank = dist.get_rank()
        except ValueError:
            rank = 0
        print(f"It requires the seed to be different for different workers to work properly in this library. "
              f"The seed for {rank} ({worker_info.id}) / {num_workers} is {np.random.get_state()[1][-5:]}. "
              f"seed = {worker_info.seed}. From [[{worker_type}]] dataloader")

    # 如果观察到以上代码打印的 state 在不同的 worker 中相同, 则可以使用下面的代码设置随机数种子.
    # see: https://pytorch.org/docs/stable/notes/randomness.html#dataloader
    # to make sure the seed is set correctly:
    # base_seed = worker_info.seed
    # random.seed((base_seed + 123456 * worker_id) % (2 ** 32 - 1))
    # np.random.seed(base_seed + (123456 * worker_id + 1) % (2 ** 32 -1))
