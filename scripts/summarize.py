"""由预测重算报告表 4、5、7，或复算读出曲线和 A40 计时。只依赖 NumPy。"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

if not __package__:  # 支持从仓库根目录直接执行脚本
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (GRID, JOINT, MAIN, READOUT, READOUT_EPOCHS, REFERENCE, SPLIT_SIZES,
                    STRUCTURE, TARGETS, TIMING_EPOCHS, Spec)
from utils import read_json, write_json
from utils.metrics import gap_comparison, mae_eV


def select(out, model):
    """只比较候选配置的最佳验证分数，测试集不参与选择。"""
    candidates = [Spec(model, weight=w) for w in GRID[model]]
    return min(candidates, key=lambda s: read_json(out / s.name / "train.json")["score"])


def write(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure(folder, spec):
    test = read_json(folder / "test.json")
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        ids, pred, truth = (saved[k] for k in ("ids", "pred", "truth"))
    expected = (test["n"], len(spec.names))
    if (pred.shape != expected or truth.shape != expected or len(np.unique(ids)) != len(ids)
            or ids.shape != (test["n"],) or list(spec.names) != test["targets"]):
        raise ValueError(f"Inconsistent prediction arrays: {folder}")
    if spec.model == "orbital":
        np.testing.assert_allclose(pred[:, 2], pred[:, 1] - pred[:, 0], atol=1e-6)
    values = mae_eV(pred, truth) * 1000
    np.testing.assert_allclose(values, test["mae_meV"], rtol=0, atol=1e-6)
    return ids, pred, truth, values, test


def costs(records):
    """独立模型的耗时和参数量相加，显存取峰值。仅重算测试集时保留空缺。"""
    tests, trains = zip(*records)
    peaks = [t.get("peak_MiB") for t in trains]
    return dict(
        train_s=sum(t["train_s"] for t in trains) if all(trains) else None,
        valid_s=sum(t["val_s"] for t in trains) if all(trains) else None,
        inference_s=sum(t["inference_s"] for t in tests),
        peak_MiB=max(peaks) if None not in peaks else None,
        parameters=sum(t["parameters"] for t in tests),
    )


def summarize(out, check=False):
    """按模型汇总测试预测，仅当三个目标齐全时输出一行主表。"""
    if not out.is_dir():
        raise FileNotFoundError(out)
    reference = read_json(REFERENCE / "metrics.json") if check else {}
    runs, tables, gaps = {}, [], {}
    controls = STRUCTURE + ("independent",) + JOINT
    for model in controls:
        specs = [s for s in MAIN if s.model == model]
        # 超参数搜索用本次验证结果，预训练权重的复核始终对应报告所列配置。
        if model in GRID and not check and all(
                (out / Spec(model, weight=w).name / "train.json").is_file() for w in GRID[model]):
            specs = [select(out, model)]
        cells, signals, cost = {}, {}, []
        for spec in specs:
            folder = out / spec.name
            if not (folder / "test.json").exists() and not check:
                continue
            ids, pred, truth, values, test = measure(folder, spec)
            if check:
                ref = reference[spec.name]
                if test["n"] != SPLIT_SIZES[-1] or test["parameters"] != ref["parameters"]:
                    raise ValueError(f"Wrong size or parameter count: {spec.name}")
                np.testing.assert_allclose(values, ref["mae_meV"], rtol=0, atol=0.01,
                                           err_msg=spec.name)
            for j, name in enumerate(spec.names):
                cells[name] = float(values[j])
                signals[name] = ids, pred[:, j]
            if "gap" in spec.names:
                gap = truth[:, -1]
                gap_ids = ids
            train = read_json(folder / "train.json") if (folder / "train.json").exists() else {}
            cost.append((test, train))
            runs[spec.name] = dict(n=test["n"], mae_meV=values.tolist())
        if len(cells) != len(TARGETS):
            continue
        if model in ("distance", "independent"):
            gaps[model] = gap_comparison(gap_ids, gap, signals)
            if check:
                np.testing.assert_allclose(gaps[model]["difference_meV"],
                                           reference["derived_meV"][model], atol=0.01, rtol=0)
        name = specs[0].name if model in JOINT else model
        tables.append(dict(model=name, **{t + "_meV": round(cells[t], 4) for t in TARGETS},
                           **costs(cost)))
    if not runs:
        raise ValueError("No main test predictions found")
    write(out / "tables.csv", tables)
    summary = dict(runs=runs, gap_comparison=gaps)
    write_json(out / "metrics.json", summary)
    for r in tables:
        print(r["model"], *(f"{r[k+'_meV']:.2f}" for k in TARGETS), "meV")
    print(gaps)
    if check:
        count = sum(len(r["mae_meV"]) for r in runs.values())
        print(f"PASS: {len(runs)} models, {count} target MAEs and {len(gaps)} gap comparisons (0.01 meV).")


def compare(folder, reference=False):
    """第 2.3、2.4 节。求和与均值比较验证集，计时只比较两套配置的前五轮。"""
    def rows(name):
        with (folder / name).open() as f:
            return list(csv.DictReader(f))

    if reference:
        curves = rows("readout.csv")
        times = rows("timing.csv")
    else:
        curves, times = [], []
        files = [folder / (model + "-gap") / "history.json" for model in READOUT]
        if all(path.exists() for path in files):
            for k, (s, m) in enumerate(zip(*[read_json(path)[:READOUT_EPOCHS] for path in files]), start=1):
                curves.append(dict(epoch=k, sum_valid_meV=1000 * s["valid_eV"][0],
                                   mean_valid_meV=1000 * m["valid_eV"][0]))
            write(folder / "readout.csv", curves)
        for pipeline in ("online", "distance"):
            run = folder / (pipeline + "-gap")
            if (run / "history.json").exists() and (run / "test.json").exists():
                seconds = read_json(run / "test.json")["inference_s"]
                for entry in read_json(run / "history.json")[:TIMING_EPOCHS]:
                    times.append(dict(pipeline=pipeline, epoch=entry["epoch"],
                                      train_s=entry["train_s"], validation_s=entry["val_s"],
                                      test_once_s=seconds if entry["epoch"] == 1 else ""))
        if len(times) == 2 * TIMING_EPOCHS:
            write(folder / "timing.csv", times)
    result = {}
    if curves:
        for mode in READOUT:
            col = mode + "_valid_meV"
            best = min(curves, key=lambda r: float(r[col]))
            result[mode] = dict(epochs=len(curves), best_epoch=int(best["epoch"]),
                                valid_meV=float(best[col]))
    if len(times) == 2 * TIMING_EPOCHS:
        for key in ("online", "distance"):
            runs = [r for r in times if r["pipeline"] == key]
            if len(runs) != TIMING_EPOCHS:
                raise ValueError("Five complete epochs required per pipeline")
            result[key] = dict(train_s=sum(float(r["train_s"]) for r in runs) / TIMING_EPOCHS,
                               valid_s=sum(float(r["validation_s"]) for r in runs) / TIMING_EPOCHS,
                               test_s=float(runs[0]["test_once_s"]))
        result["speedup"] = {k: result["online"][k] / result["distance"][k]
                             for k in result["online"]}
    if not result:
        raise ValueError("Need both readout histories or two complete five-epoch timings.")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("main", "check", "compare"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--reference", action="store_true", help="Use published readout and timing data")
    args = parser.parse_args()
    if args.action == "compare":
        compare(REFERENCE if args.reference else args.out, args.reference)
    elif args.reference:
        parser.error("--reference is only valid for compare")
    else:
        summarize(args.out, check=args.action == "check")
