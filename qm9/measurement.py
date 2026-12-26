"""统一计时和显存采样。GPU 同步前的主机时间不能代表实际运行耗时。"""
import os
import subprocess
import threading
import time

import jittor as jt


def timed(fn):
    """把尚未结束的上一步排除在计时区间外，并等待本步 GPU 工作结束。"""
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
        self.samples = []
        self.errors = 0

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
                    self.samples.append((time.monotonic(), sum(own)))
            except (OSError, ValueError, subprocess.SubprocessError):
                self.errors += 1
            self.done.wait(max(0, self.interval - (time.monotonic() - start)))

    def __enter__(self):
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()

    def report(self):
        # 训练中也会读取报告，先固定当前样本范围。
        samples = self.samples.copy()
        return dict(peak_MiB=max((v for _, v in samples), default=None),
                    samples=len(samples), errors=self.errors,
                    target_interval_ms=1000*self.interval,
                    max_gap_ms=max((1000*(b[0]-a[0]) for a, b in
                                    zip(samples, samples[1:])), default=None))
