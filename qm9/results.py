"""Recompute all reported MAEs from predictions. Reference scores are never used to train."""
import csv
import json
from pathlib import Path

import numpy as np

from .protocol import TARGETS, STRUCTURE, JOINT, MAIN, GRID, Spec, gap_comparison
from .suite import select

REFERENCE = Path(__file__).resolve().parents[1] / "reference"


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure(folder, spec):
    test = read(folder/"test.json")
    with np.load(folder/"predictions.npz", allow_pickle=False) as saved:
        ids, pred, truth = (saved[k] for k in ("ids", "pred", "truth"))
    expected = (test["n"], len(spec.names))
    if (pred.shape != expected or truth.shape != expected or len(np.unique(ids)) != len(ids)
            or ids.shape != (test["n"],) or list(spec.names) != test["targets"]):
        raise ValueError(f"Inconsistent prediction arrays: {folder}")
    if spec.model == "orbital":
        np.testing.assert_allclose(pred[:, 2], pred[:, 1]-pred[:, 0], atol=1e-6)
    values = np.abs(pred.astype(float)-truth).mean(axis=0)*1000
    np.testing.assert_allclose(values, test["mae_meV"], rtol=0, atol=1e-6)
    return ids, pred, truth, values, test


def summarize(out, check=False):
    if not out.is_dir():
        raise FileNotFoundError(out)
    reference = read(REFERENCE/"metrics.json") if check else {}
    runs, tables, gaps = {}, [], {}
    controls = STRUCTURE + ("independent",) + JOINT
    for model in controls:
        specs = [s for s in MAIN if s.model == model]
        # A sweep always ranks candidates by validation only. Do not mix multiple test configurations.
        if model in GRID and not check and all(
                (out/Spec(model, weight=w).name/"train.json").is_file() for w in GRID[model]):
            specs = [select(out, model)]
        cells, signals, cost = {}, {}, []
        for spec in specs:
            folder = out/spec.name
            if not (folder/"test.json").exists() and not check:
                continue
            ids, pred, truth, values, test = measure(folder, spec)
            if check:
                ref = reference[spec.name]
                if test["n"] != 13084 or test["parameters"] != ref["parameters"]:
                    raise ValueError(f"Wrong size or parameter count: {spec.name}")
                np.testing.assert_allclose(values, ref["mae_meV"], rtol=0, atol=0.01,
                                           err_msg=spec.name)
            for j, name in enumerate(spec.names):
                cells[name] = float(values[j])
                signals[name] = ids, pred[:, j]
            if "gap" in spec.names:
                gap = truth[:, -1]
                gap_ids = ids
            train = read(folder/"train.json") if (folder/"train.json").exists() else {}
            cost.append((test, train))
            runs[spec.name] = dict(n=test["n"], mae_meV=values.tolist())
        if len(cells) != 3:
            continue
        if model in ("distance", "independent"):
            gaps[model] = gap_comparison(gap_ids, gap, signals)
            if check:
                np.testing.assert_allclose(gaps[model]["difference_meV"],
                                           reference["derived_meV"][model], atol=0.01, rtol=0)
        train_total = valid_total = peak = None
        if all(t for _, t in cost):
            train_total = sum(t["train_s"] for _, t in cost)
            valid_total = sum(t["val_s"] for _, t in cost)
            samples = [t["peak_MiB"] for _, t in cost]
            if None not in samples:
                peak = max(samples)
        tables.append(dict(model=specs[0].name if model in JOINT else model,
                           **{name+"_meV": round(cells[name], 4) for name in TARGETS},
                           train_s=train_total, valid_s=valid_total,
                           inference_s=sum(t["inference_s"] for t, _ in cost),
                           peak_MiB=peak, parameters=sum(t["parameters"] for t, _ in cost)))
    if not runs:
        raise ValueError("No main test predictions found")
    write(out/"tables.csv", tables)
    summary = dict(runs=runs, gap_comparison=gaps)
    (out/"metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    for r in tables:
        print(r["model"], *(f"{r[k+'_meV']:.2f}" for k in TARGETS), "meV")
    print(gaps)
    if check:
        print("PASS: 18 models, 24 target MAEs and both per-molecule differences (0.01 meV).")
