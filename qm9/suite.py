"""Isolate training processes for per-run peak memory, evaluate only the selected heads."""
import json
import subprocess
import sys
from .protocol import GRID, GROUPS, Spec


def select(out, model):
    candidates = [Spec(model, weight=w) for w in GRID[model]]
    return min(candidates, key=lambda s: json.loads((out/s.name/"train.json").read_text())["score"])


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

        for spec in specs:
            cmd = [sys.executable, "-m", "qm9", "train", spec.model, "--target", spec.target,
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
    if a.stage == "train":
        return
    from .comparisons import compare
    if a.group == "readout":
        compare(a.out)
        return
    import jittor as jt
    jt.flags.use_cuda = int(a.device == "cuda")
    from .engine import evaluate
    for spec in specs:
        if spec.model not in ("sum", "mean"):
            evaluate(spec, a.data, a.out/spec.name, a.weights, a.limit)
            jt.gc()
    if a.group in ("all", "timing") and (not a.epochs or a.epochs >= 5):
        compare(a.out)
    if a.group != "timing":
        from .results import summarize
        summarize(a.out)
