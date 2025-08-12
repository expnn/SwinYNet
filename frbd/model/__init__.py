# -*- coding: utf-8 -*-

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from frbd.base.config import CfgNode
from frbd.utils import get_resume_info
from frbd.utils import get_logger
from frbd.utils import import_class


def create_model(config: CfgNode):
    logger = get_logger('.model')
    model_cls = import_class(config.model.name, '.model')
    kwargs = config.model.args or {}
    model = model_cls(**kwargs)
    rank = 0
    if config.run.gpus > 1:
        rank = dist.get_rank()

    resume_info = get_resume_info(config)
    if rank == 0 and resume_info:
        pretrained_path = resume_info['model_path']
        logger.info("Load weights from %s", pretrained_path)
        # noinspection PyTypeChecker
        weights = torch.load(pretrained_path, map_location='cpu', weights_only=True)
        model.load_state_dict(weights)

    if config.run.gpus > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model.to(config.run.device)
        model = DistributedDataParallel(model, device_ids=[config.run.local_rank], **config.ddp)
    elif config.run.gpus == 1:
        model.to(config.run.device)
    else:
        raise ValueError("number of gpus should be a positive number. ")

    return model
