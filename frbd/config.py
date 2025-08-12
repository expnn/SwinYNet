# -*- coding: utf-8 -*-

import os
from frbd.base.config import CfgNode  # noqa: F401

__SCRIPT_PATH = os.path.abspath(__file__)
__SCRIPT_DIR = os.path.dirname(__SCRIPT_PATH)
PROJECT_DIR = os.path.dirname(__SCRIPT_DIR)
SRC_ROOT = os.path.join(PROJECT_DIR, 'frbd')
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
CACHE_DIR = os.path.join(PROJECT_DIR, 'cache')

rcParams = dict()

def project_name() -> str:
    return os.path.basename(SRC_ROOT)


_VALID_TYPES = {tuple, list, str, int, float, bool, type(None)}


def convert_to_dict(cfg_node, key_list=()):
    """ Convert a config node to dictionary """
    if not isinstance(cfg_node, CfgNode):
        if type(cfg_node) not in _VALID_TYPES:
            print("Key {} with value {} is not a valid type; valid types: {}".format(
                ".".join(key_list), type(cfg_node), _VALID_TYPES), )
        return cfg_node
    else:
        cfg_dict = dict(cfg_node)
        for k, v in cfg_dict.items():
            cfg_dict[k] = convert_to_dict(v, key_list + (k, ))
        return cfg_dict
