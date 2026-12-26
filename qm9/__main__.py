"""Command line for the final QM9 experiments."""
import argparse
import json
import os
from pathlib import Path

from .protocol import GROUPS, MODELS, TARGETS, Spec


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return int(value)


def main():
    parser = argparse.ArgumentParser(prog="python -m qm9", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "stats", "train", "evaluate", "suite", "summarize", "check", "compare"):
        p = sub.add_parser(name)
        if name not in ("summarize", "check", "compare"):
            p.add_argument("--data", type=Path, default=Path("data"))
        if name not in ("prepare", "stats"):
            p.add_argument("--out", type=Path, default=Path("runs"))
        if name in ("train", "evaluate", "suite"):
            p.add_argument("--limit", type=positive, help="Smoke test: first N rows per split")
            p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        if name in ("evaluate", "suite"):
            p.add_argument("--weights", type=Path, help="Directory of released NPZ checkpoints")
        if name in ("train", "suite"):
            p.add_argument("--epochs", type=positive, help="Shorten each training window")
        if name in ("train", "evaluate"):
            p.add_argument("model", choices=MODELS)
            p.add_argument("--target", choices=TARGETS, default="gap")
            p.add_argument("--weight", type=float, help="Consistency λ or gap supervision α")
        if name == "suite":
            p.add_argument("group", choices=GROUPS)
            p.add_argument("--stage", choices=("both", "train", "evaluate"), default="both")
        if name == "compare":
            p.add_argument("--reference", action="store_true", help="Use the archived measurements")
    a = parser.parse_args()
    if a.action == "compare":
        from .comparisons import compare
        from .results import REFERENCE
        return compare(REFERENCE if a.reference else a.out, a.reference)
    if a.action in ("check", "summarize"):
        from .results import summarize
        return summarize(a.out, check=a.action == "check")
    if a.action == "suite":
        from .suite import suite
        return suite(a)
    if a.action in ("stats", "prepare"):
        from .data import prepare, statistics, load
        if a.action == "prepare":
            return prepare(a.data)
        return print(json.dumps(statistics(load(a.data)), indent=2))

    spec = Spec(a.model, a.target, a.weight)
    folder = a.out / spec.name
    import jittor as jt
    jt.flags.use_cuda = int(a.device == "cuda")
    from .engine import train, evaluate
    if a.action == "train":
        if a.epochs and a.epochs > spec.epochs:
            parser.error(f"Maximum for {spec.model} is {spec.epochs} epochs")
        return train(spec, a.data, folder, a.epochs or spec.epochs, a.limit)
    evaluate(spec, a.data, folder, a.weights, a.limit)


if __name__ == "__main__":
    os.environ.setdefault("use_cutlass", "0")
    main()
