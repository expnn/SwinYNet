# -*- coding: utf-8 -*-
import os
import torch
from torch import nn
import warnings
from typing import Literal
import torch.utils.checkpoint as checkpoint

from frbd.config import CACHE_DIR


class CheckpointInterface(nn.Module):
    def __init__(self, use_checkpoint: bool = False):
        super().__init__()
        self.use_checkpoint = use_checkpoint

    def checkpointing(self, m: nn.Module):
        if self.use_checkpoint:
            return checkpoint.checkpoint(m)
        else:
            return m


class PretrainedModelInterface(nn.Module):
    # def __init_subclass__(cls, **kwargs):
    #     super().__init_subclass__(**kwargs)
    #
    #     def init_decorator(previous_init):
    #         def new_init(self, *args,
    #                      pretrained_weights: str | dict = None,
    #                      missing_pretrained_weights: Literal['error', 'ignore', 'warn'] = 'error',
    #                      **kwargs_):
    #             print(kwargs_)
    #             print(missing_pretrained_weights)
    #             print(pretrained_weights)
    #             previous_init(self, *args, **kwargs_)
    #             if type(self) is cls:
    #                 self.__post_init__(pretrained_weights, missing_pretrained_weights)
    #         return new_init
    #
    #     # cls.__init__ = init_decorator(cls.__init__)  # 与下面一行具有相同的作用, 但是会在 Pycharm 中产生一个警告.
    #     setattr(cls, '__init__', init_decorator(cls.__init__))

    def __init_weights__(self, weights: dict | str = None,
                         missing_pretrained_weights: Literal['error', 'ignore', 'warn'] = 'error',
                         verbose: bool = False, cls_name: str = None):
        if isinstance(weights, str):
            weights = os.path.join(CACHE_DIR, weights)
            sd = torch.load(weights, map_location='cpu')  # noqa
        else:
            sd = weights

        if sd:
            if missing_pretrained_weights == 'error':
                missing_keys, unexpected_keys = self.load_state_dict(sd)
            else:
                missing_keys, unexpected_keys = self.load_state_dict(sd, strict=False)
            if verbose:
                print(f"Loaded pretrained weights for {cls_name or type(self).__name__}")
            if unexpected_keys:
                raise RuntimeError(f"Unexpected keys in pretrained weights for {cls_name or type(self).__name__}: "
                                   f"{','.join(unexpected_keys)}")
            if missing_keys and missing_pretrained_weights == 'warn':
                warnings.warn(f"Missing keys in pretrained weights for {cls_name or type(self).__name__}: "
                              f"{','.join(missing_keys)}")

    # @staticmethod
    # def pretrained(previous_init):
    #     def new_init(self, *args, **kwargs):
    #         pretrained_weights = kwargs.pop('pretrained_weights', None)
    #         missing_pretrained_weights = kwargs.pop('missing_pretrained_weights', 'error')
    #         verbose = kwargs.pop('verbose', False)
    #         previous_init(self, *args, **kwargs, pretrained_weights=None, missing_pretrained_weights='ignore')
    #         self.__post_init_weights__(pretrained_weights, missing_pretrained_weights, verbose)
    #
    #     return new_init

    # @staticmethod
    # def pretrained(previous_init):
    #     def new_init(self, *args, pretrained_weights: dict | str = None,
    #                  missing_pretrained_weights: Literal['error', 'ignore', 'warn'] = 'error',
    #                  verbose: bool = False, **kwargs):
    #         previous_init(self, *args, **kwargs)
    #         self.__post_init_weights__(pretrained_weights, missing_pretrained_weights, verbose)
    #
    #     return new_init


def pretrained(cls):
    # assert issubclass(cls, PretrainedModelInterface), \
    #     "This decorator must be used for subclasses of UNetPretrainedModelInterface"
    #
    # cls.__init__ = PretrainedModelInterface.pretrained(cls.__init__)

    class Subclass(cls, PretrainedModelInterface):
        def __init__(self, *args, pretrained_weights: dict | str = None,
                     missing_pretrained_weights: Literal['error', 'ignore', 'warn'] = 'error',
                     verbose: bool = False, **kwargs):
            super().__init__(*args, **kwargs)
            self.__init_weights__(pretrained_weights, missing_pretrained_weights, verbose,
                                  cls_name=cls.__name__)

    return Subclass


def inference_only(cls):
    assert issubclass(cls, nn.Module), \
        "This decorator must be used for subclasses of nn.Module"

    def inference_only_forward_wrapper(forward_func):
        def inference_only_forward(self, *args, **kwargs):
            with torch.inference_mode():
                return forward_func(self, *args, **kwargs)

        return inference_only_forward

    def new_init_wrapper(original_init):
        def __init__(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            self.eval()
            for param in self.parameters():
                param.requires_grad = False
        return __init__

    cls.__init__ = new_init_wrapper(cls.__init__)
    cls.forward = inference_only_forward_wrapper(cls.forward)

    return cls
