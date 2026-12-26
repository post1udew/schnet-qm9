"""训练计时、显存监测及逐分子评价。离线处理结果时只需要 NumPy。"""
import os
import subprocess
import threading
import time

import numpy as np

from config import REF, TARGETS


def timed(fn):
    """把尚未结束的上一步排除在计时区间外，并等待本步 GPU 工作结束。"""
    import jittor as jt
    jt.sync_all(True)
    start = time.perf_counter()
    result = fn()
    jt.sync_all(True)
    return result, time.perf_counter() - start


class Memory:
    """按 PID 记录 nvidia-smi 的进程显存。采样峰值可能漏掉很短的分配。"""

    def __init__(self, interval_ms):
        self.interval = interval_ms / 1000
        self.done = threading.Event()
        self.peak = None

    def _sample(self):
        while not self.done.is_set():
            start = time.monotonic()
            try:
                lines = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                     "--format=csv,noheader,nounits"], text=True, timeout=3).splitlines()
                own = [int(row.split(",")[1]) for row in lines
                       if row.split(",")[0].strip() == str(os.getpid())]
                if own:
                    self.peak = max(self.peak or 0, sum(own))
            except FileNotFoundError:
                return  # 未安装 nvidia-smi，保留空值。
            except (OSError, ValueError, subprocess.SubprocessError):
                pass  # 跳过单次采样失败，不中断训练。
            self.done.wait(max(0, self.interval - (time.monotonic() - start)))

    def __enter__(self):
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()


def mae_eV(pred, truth):
    """统一训练验证和离线核验的误差口径，行对应分子，列对应目标。"""
    if pred.ndim != 2 or pred.shape != truth.shape or len(pred) == 0:
        raise ValueError("Expected matching non-empty [molecules, targets] arrays")
    result = np.abs(pred.astype(float) - truth).mean(axis=0)
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite MAE")
    return result


def score(mae):
    """单目标取验证 MAE，多任务按报告第 4.3 节计算归一化均值。"""
    return float(np.mean(np.asarray(mae) / REF)) if len(mae) == 3 else float(mae[0])


def gap_comparison(ids, gap, predictions):
    """按分子编号对齐两条轨道，逐分子做差后再对原始能隙标签求 MAE。"""
    ids = np.asarray(ids)
    n = len(ids)
    expected = np.argsort(ids)
    if len(np.unique(ids)) != n or np.shape(gap) != (n,):
        raise ValueError("Invalid reference IDs or labels")
    cols = []
    for name in TARGETS:
        keys, values = predictions[name]
        order = np.argsort(keys)
        if not np.array_equal(ids[expected], keys[order]) or np.shape(values) != (n,):
            raise ValueError(f"{name}: incomplete, repeated or foreign IDs")
        cols.append(values[order].astype(float))
    homo, lumo, direct_gap = cols
    direct = abs(direct_gap - gap[expected]) * 1000
    derived = abs((lumo - homo) - gap[expected]) * 1000
    return dict(n=n, direct_meV=float(direct.mean()), difference_meV=float(derived.mean()),
                better=int((derived < direct).sum()), direct_at_60=int((direct <= 60).sum()),
                difference_at_60=int((derived <= 60).sum()))
