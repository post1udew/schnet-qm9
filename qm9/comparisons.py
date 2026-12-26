"""Reconstruct the two validation curves and the A40 timing comparison."""
import csv
import json
from .results import read, write


def compare(folder, reference=False):
    def rows(name):
        with (folder/name).open() as f:
            return list(csv.DictReader(f))

    if reference:
        curves = rows("readout.csv")
        times = rows("timing.csv")
    else:
        curves, times = [], []
        files = [folder/(model+"-gap")/"history.json" for model in ("sum", "mean")]
        if all(path.exists() for path in files):
            for k, (s, m) in enumerate(zip(*[read(path)[:50] for path in files]), start=1):
                curves.append(dict(epoch=k, sum_valid_meV=1000*s["valid_eV"][0],
                                   mean_valid_meV=1000*m["valid_eV"][0]))
            write(folder/"readout.csv", curves)
        for pipeline in ("online", "distance"):
            run = folder/(pipeline+"-gap")
            if (run/"history.json").exists() and (run/"test.json").exists():
                seconds = read(run/"test.json")["inference_s"]
                for entry in read(run/"history.json")[:5]:
                    times.append(dict(pipeline=pipeline, epoch=entry["epoch"],
                                      train_s=entry["train_s"], validation_s=entry["val_s"],
                                      test_once_s=seconds if entry["epoch"] == 1 else ""))
        if len(times) == 10:
            write(folder/"timing.csv", times)
    result = {}
    if curves:
        for mode in ("sum", "mean"):
            col = mode+"_valid_meV"
            best = min(curves, key=lambda r: float(r[col]))
            result[mode] = dict(epochs=len(curves), best_epoch=int(best["epoch"]),
                                valid_meV=float(best[col]))
    if len(times) == 10:
        for key in ("online", "distance"):
            runs = [r for r in times if r["pipeline"] == key]
            if len(runs) != 5:
                raise ValueError("Five complete epochs required per pipeline")
            result[key] = dict(train_s=sum(float(r["train_s"]) for r in runs)/5,
                               valid_s=sum(float(r["validation_s"]) for r in runs)/5,
                               test_s=float(runs[0]["test_once_s"]))
        result["speedup"] = {k: result["online"][k]/result["distance"][k]
                             for k in result["online"]}
    if not result:
        raise ValueError("Need both readout histories or two complete five-epoch timings.")
    print(json.dumps(result, indent=2))
    return result
