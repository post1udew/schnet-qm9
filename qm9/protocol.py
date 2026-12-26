"""The experiment matrix used in the presentation. This module needs NumPy only."""
from dataclasses import dataclass
from typing import Optional
import numpy as np

TARGETS = ("homo", "lumo", "gap")
STRUCTURE = ("distance", "bond", "angle", "combined")
JOINT = ("shared", "branched", "orbital")
READOUT = ("sum", "mean")
MODELS = ("online",) + READOUT + STRUCTURE + ("independent",) + JOINT
GRID = {"branched": (0., 0.01, 0.1), "orbital": (0., 0.1, 1.)}
DEFAULT = {"branched": 0.1, "orbital": 0.}
# Fixed validation MAE denominators (eV), never inferred from the test partition.
REF = np.array([0.042153446277290146, 0.03602501459697067, 0.06498110448786545])


@dataclass(frozen=True)
class Spec:
    model: str
    target: str = "gap"
    weight: Optional[float] = None

    def __post_init__(self):
        if self.model not in MODELS or self.target not in TARGETS:
            raise ValueError("Unknown model or target")
        if self.target != "gap" and self.model not in STRUCTURE + ("independent",):
            raise ValueError("Specify --target only for structure or independent models")
        if self.model in GRID:
            if self.weight is None:
                object.__setattr__(self, "weight", DEFAULT[self.model])
            if self.weight not in GRID[self.model]:
                raise ValueError(f"Use a weight in {GRID[self.model]}")
        elif self.weight is not None:
            raise ValueError("Only branched and orbital use --weight")

    @property
    def names(self):
        return TARGETS if self.model in JOINT else (self.target,)

    @property
    def name(self):
        if self.model in GRID:
            return f"{self.model}-{self.weight:g}"
        return self.model if self.model in JOINT else f"{self.model}-{self.target}"

    @property
    def epochs(self):
        return 5 if self.model == "online" else 50 if self.model in READOUT else 100

    @property
    def patience(self):
        return 15 if self.model in STRUCTURE + READOUT else None

    def settings(self):
        online = self.model == "online"
        return dict(model=self.model, targets=list(self.names), weight=self.weight, seed=42,
                    epochs=self.epochs, patience=self.patience, train_batch=8 if online else 32,
                    eval_batch=8 if online else 512, lr=0.0001 if online else 0.0002,
                    selection="normalized_mae" if self.model in JOINT else "mae_eV")


STRUCTURE_RUNS = [Spec(m, t) for m in STRUCTURE for t in TARGETS]
MULTI_RUNS = [Spec("independent", t) for t in TARGETS] + [Spec(m) for m in JOINT]
MAIN = STRUCTURE_RUNS + MULTI_RUNS
SEARCH = [Spec(m, weight=w) for m in GRID for w in GRID[m]]
GROUPS = dict(main=MAIN, structure=STRUCTURE_RUNS, multitask=MULTI_RUNS, search=SEARCH,
              readout=[Spec(m) for m in READOUT], timing=[Spec("online"), Spec("distance")])
GROUPS["all"] = list(dict.fromkeys(GROUPS["readout"] + GROUPS["timing"] + MAIN + SEARCH))


def score(mae):
    return float(np.mean(mae / REF)) if len(mae) == 3 else float(mae[0])


def gap_comparison(ids, gap, predictions):
    """Join by original molecule ID. Subtract predictions, never aggregate MAEs."""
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
    h, l, g = cols
    direct = abs(g - gap[expected]) * 1000
    derived = abs((l-h) - gap[expected]) * 1000
    return dict(n=n, direct_meV=float(direct.mean()), difference_meV=float(derived.mean()),
                better=int((derived < direct).sum()), direct_at_60=int((direct <= 60).sum()),
                difference_at_60=int((derived <= 60).sum()))
