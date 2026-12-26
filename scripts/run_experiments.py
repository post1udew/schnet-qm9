"""按报告分组执行实验。每个训练任务使用独立进程，避免显存和随机状态跨任务保留。"""
from pathlib import Path
import subprocess
import sys

if not __package__:  # 支持从仓库根目录直接执行脚本
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import GRID, GROUPS, READOUT, TIMING_EPOCHS, parser_for
from utils import setup_device
from scripts.summarize import compare, select, summarize

TRAIN = Path(__file__).resolve().parents[1] / "train.py"


def suite(a):
    if a.weights and (a.stage != "evaluate" or a.group not in ("main", "structure", "multitask")):
        raise ValueError("Use --stage evaluate and main, structure or multitask with --weights")
    if a.group == "search" and a.stage == "evaluate":
        raise ValueError("The hyperparameter search uses validation only")
    specs = GROUPS[a.group]
    if a.stage != "evaluate":
        conflicts = [s.name for s in specs if (a.out / s.name).exists()]
        if conflicts:
            raise FileExistsError(f"Use a fresh --out. Already exists: {conflicts}")

        # 调用单模型入口，训练和超参数选择使用同一套设置。
        for spec in specs:
            cmd = [sys.executable, str(TRAIN), spec.model, "--target", spec.target,
                   "--out", str(a.out), "--data", str(a.data), "--device", a.device]
            if spec.weight is not None:
                cmd += ["--weight", str(spec.weight)]
            if a.limit:
                cmd += ["--limit", str(a.limit)]
            if a.epochs:
                cmd += ["--epochs", str(min(a.epochs, spec.epochs))]
            subprocess.run(cmd, check=True)
    if a.group in ("search", "all"):
        chosen = {k: select(a.out, k) for k in GRID}
        print("Validation selection:", [s.name for s in chosen.values()])
        specs = [s for s in specs if s.model not in GRID or s == chosen[s.model]]
    if a.stage == "train" or a.group == "search":
        return
    if a.group == "readout":
        compare(a.out)
        return
    jt = setup_device(a.device)
    from evaluate import evaluate
    for spec in specs:
        if spec.model not in READOUT:
            evaluate(spec, a.data, a.out / spec.name, a.weights, a.limit)
            jt.gc()
    if a.group == "all" or (a.group == "timing" and (a.epochs or TIMING_EPOCHS) >= TIMING_EPOCHS):
        compare(a.out)
    if a.group != "timing":
        summarize(a.out)


if __name__ == "__main__":
    suite(parser_for("suite").parse_args())
