"""报告第 2–4 节的固定配置、实验组合与公共命令行参数。"""
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

SEED = 42
TARGETS = ("homo", "lumo", "gap")
COLUMNS = slice(2, 5)  # QM9 的三列原始标签，单位为 eV
SPLIT_SIZES = (104664, 13083, 13084)
BACKBONE = dict(hidden_channels=128, num_filters=128, num_interactions=6,
                num_gaussians=50, cutoff=10., max_num_neighbors=32, readout="add")
ANGLE_CUTOFF = 3.0
ANGLE_BASIS = 8
ANGLE_DIM = 32
SHARED_DEPTH = 4
TRAIN_BATCH, EVAL_BATCH, LR = 32, 512, 0.0002
ONLINE_BATCH, ONLINE_LR = 8, 0.0001
EPOCHS, PATIENCE = 100, 15
TIMING_EPOCHS, READOUT_EPOCHS = 5, 50
REFERENCE = Path(__file__).resolve().parent / "reference"

READOUT = ("sum", "mean")
STRUCTURE = ("distance", "bond", "angle", "combined")
JOINT = ("shared", "branched", "orbital")
MODELS = ("online",) + READOUT + STRUCTURE + ("independent",) + JOINT
GRID = {"branched": (0., 0.01, 0.1), "orbital": (0., 0.1, 1.)}
DEFAULT = {"branched": 0.1, "orbital": 0.}
# 表 4 距离基线各目标的最佳验证 MAE。归一化选模时不读取测试集。
REF = (0.042153446277290146, 0.03602501459697067, 0.06498110448786545)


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
        """保持正式权重的文件名及结果目录不变。"""
        if self.model in GRID:
            return f"{self.model}-{self.weight:g}"
        return self.model if self.model in JOINT else f"{self.model}-{self.target}"

    @property
    def epochs(self):
        if self.model == "online":
            return TIMING_EPOCHS
        return READOUT_EPOCHS if self.model in READOUT else EPOCHS

    @property
    def patience(self):
        return PATIENCE if self.model in STRUCTURE + READOUT else None

    def batch_size(self, training):
        if self.model == "online":
            return ONLINE_BATCH
        return TRAIN_BATCH if training else EVAL_BATCH

    def settings(self):
        return dict(model=self.model, targets=list(self.names), weight=self.weight, seed=SEED,
                    epochs=self.epochs, patience=self.patience, train_batch=self.batch_size(True),
                    eval_batch=self.batch_size(False), lr=ONLINE_LR if self.model == "online" else LR,
                    selection="normalized_mae" if self.model in JOINT else "mae_eV")


STRUCTURE_RUNS = [Spec(m, t) for m in STRUCTURE for t in TARGETS]
MULTI_RUNS = [Spec("independent", t) for t in TARGETS] + [Spec(m) for m in JOINT]
MAIN = STRUCTURE_RUNS + MULTI_RUNS
SEARCH = [Spec(m, weight=w) for m in GRID for w in GRID[m]]
GROUPS = dict(main=MAIN, structure=STRUCTURE_RUNS, multitask=MULTI_RUNS, search=SEARCH,
              readout=[Spec(m) for m in READOUT], timing=[Spec("online"), Spec("distance")])
# 计时与主表共用距离基线，搜索与主表共用相同系数的模型。
GROUPS["all"] = list(dict.fromkeys(GROUPS["readout"] + GROUPS["timing"] + MAIN + SEARCH))


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return int(value)


def parser_for(action):
    parser = argparse.ArgumentParser(description="QM9 · SchNet")
    if action == "suite":
        parser.add_argument("group", choices=GROUPS)
        parser.add_argument("--stage", choices=("both", "train", "evaluate"), default="both")
    else:
        parser.add_argument("model", choices=MODELS)
        parser.add_argument("--target", choices=TARGETS, default="gap")
        parser.add_argument("--weight", type=float, help="Consistency λ or gap supervision α")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--limit", type=positive, help="First N molecules of each split for a smoke test")
    if action != "train":
        parser.add_argument("--weights", type=Path, help="Directory of released NPZ checkpoints")
    if action != "evaluate":
        parser.add_argument("--epochs", type=positive, help="Shorten the training window")
    return parser
