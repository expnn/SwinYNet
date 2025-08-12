# -*- coding: utf-8 -*-

import os
from glob import glob
from frbd.config import DATA_DIR


def get_file_path_by_id(example_id: str) -> str:
    example_type, example_subid, example_key = example_id.split('/')
    if example_type == 'obs':
        if example_subid == 'frex':
            files = list(glob(os.path.join(DATA_DIR, 'frb-frex', "*", f"{example_key}.fits")))
        else:
            files = list(glob(os.path.join(DATA_DIR, f'frb-{example_subid}', f"{example_key}*.msgpack.gz")))
        if not files:
            raise ValueError(f"file path for {example_id} not found")
        elif len(files) > 1:
            raise ValueError(f"multiple files found for {example_id}")
        return files[0]
    else:
        assert example_type == 'simu'
        _, simu_id, key = example_id.split('/')
        return os.path.join(DATA_DIR, 'simu-burst', f"simu-burst-{simu_id}", f"{key}.msgpack.gz")


def get_relative_path_by_id(example_id: str) -> str:
    abs_path = get_file_path_by_id(example_id)
    path = abs_path[len(DATA_DIR):]
    path = path.lstrip(os.path.sep)
    return path
