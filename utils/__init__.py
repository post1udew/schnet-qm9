"""训练和评测共用的设备初始化与文件读写。"""
import json
import os
from tempfile import NamedTemporaryFile

import numpy as np


def setup_device(device):
    """推迟导入 Jittor，查看帮助或离线汇总时无需编译算子。"""
    os.environ.setdefault("use_cutlass", "0")
    import jittor as jt
    jt.flags.use_cuda = int(device == "cuda")
    return jt


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_npz(path, arrays):
    """写完后再替换目标文件，防止评测进程读到未写完的参数。"""
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(f, **arrays)
    os.replace(f.name, path)
