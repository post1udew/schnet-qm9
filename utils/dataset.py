"""第 1 节 QM9 划分、样本统计与训练批次。运行 python -m utils.dataset prepare。"""
import argparse
import sys
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

if not __package__:  # 支持从仓库根目录直接执行脚本
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import BACKBONE, COLUMNS, SEED
from utils import setup_device
from utils.geometry import geometry, indices

RAW_SHA = "8d1aa52c8d5d38e08ce8289d09042d8f805e34f369b56d4d153ae55e5826a18b"
SPLIT_SHA = {
    "ids": "2d42914a575d1cffa1ea86334398635ade4af9f4e656639d30056c61aab92e00",
    "train": "12298789edeadea26259019f2213d7b30ae9b88cddbaa07e471d8ba0df12cea1",
    "valid": "76c83e09b97e847ee03e5fc9d86d9f7380b8707b3df12be03afca53c28a11d73",
    "test": "4ada55bd0882a8ca04774b4e146256e288e04ed5e604fb114a51d3e5a94897ec",
}


def verify(split):
    for key, expected in SPLIT_SHA.items():
        if sha256(split[key].astype("<i8").tobytes()).hexdigest() != expected:
            raise ValueError(f"QM9 {key} mismatch. Check the dataset and JittorGeometric version.")


def source(root):
    """校验预处理文件后再加载，避免环境中的 RDKit 触发另一条数据处理流程。"""
    from importlib.util import find_spec
    if find_spec("rdkit"):
        raise RuntimeError("Use a clean environment without RDKit for the fixed QM9 release.")
    raw = root / "raw" / "qm9.pkl"
    if not raw.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download("Drug-Data/QM9", "qm9.pkl", repo_type="dataset", local_dir=raw.parent)
    digest = sha256()
    with raw.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != RAW_SHA:
        raise ValueError("Unexpected qm9.pkl. Refusing to deserialize a different file.")
    from jittor_geometric.datasets import QM9
    return QM9(str(root))


def cache_geometry(ds, folder):
    ids = ds.data.idx.numpy().ravel().copy()
    split = {k: v.numpy().copy() for k, v in ds.get_idx_split(seed=SEED).items()}
    verify(dict(ids=ids, **split))
    pos = ds.data.pos.numpy().astype(np.float32)
    z = ds.data.z.numpy().ravel().astype(np.int32)
    y = ds.data.y.numpy()[:, COLUMNS].copy()
    nodes = ds.slices["pos"].numpy().ravel().astype(np.int64)
    if not np.isfinite(y).all() or not np.isfinite(pos).all():
        raise ValueError("Non-finite QM9 label or coordinate")
    arrays = dict(ids=ids, z=z, y=y, pos=pos, nodes=nodes, **split, **geometry(ds, nodes, pos))
    for key, arr in arrays.items():
        np.save(folder / key, arr)


def prepare(root):
    setup_device("cpu")
    root.mkdir(parents=True, exist_ok=True)
    folder = root / "geometry"
    if not folder.exists():
        ds = source(root)
        with TemporaryDirectory(dir=root) as tmp:
            cache_geometry(ds, Path(tmp))
            Path(tmp).rename(folder)


def load(root):
    folder = root / "geometry"
    if not folder.is_dir():
        raise FileNotFoundError("Run python -m utils.dataset prepare first")
    arrays = {f.stem: np.load(f, mmap_mode="r") for f in folder.glob("*.npy")}
    verify(arrays)
    return SimpleNamespace(**arrays)


def statistics(data):
    """只用训练集统计空间边、键型和标签关系。"""
    rows = data.train
    spatial = linked = complete = multiple = 0
    for start in range(0, len(rows), 2048):
        slot, _, base = indices(data.edges, rows[start:start + 2048])
        mask = data.dist[slot] <= BACKBONE["cutoff"]
        types = data.labels[slot]
        spatial += int(mask.sum())
        linked += int(np.count_nonzero(types[mask]))
        complete += int(np.logical_and.reduceat(mask, base).sum())
        multiple += int(np.logical_or.reduceat((types == 2) | (types == 3), base).sum())
    h, l, g = data.y[rows].astype(float).T
    return dict(train=len(rows), valid=len(data.valid), test=len(data.test),
                directed_edges=spatial, directed_bonds=linked, fully_connected=complete,
                with_double_or_triple=multiple, gap_residual_meV=1000 * np.abs(g - (l - h)).mean())


def batches(data, rows, size, model):
    """先拼接各分子的节点，按批内偏移量平移空间边与化学键。"""
    import jittor as jt

    def tensor(a):
        return jt.array(np.ascontiguousarray(a)).stop_grad()

    for start in range(0, len(rows), size):
        chunk = rows[start:start + size]
        node, n, base = indices(data.nodes, chunk)
        slot, count, _ = indices(data.edges, chunk)
        pair = data.pair[:, slot] + np.repeat(base.astype(np.int32), count)
        d = data.dist[slot]
        use = d <= BACKBONE["cutoff"]
        b = SimpleNamespace(z=tensor(data.z[node]), batch=tensor(np.repeat(
            np.arange(len(chunk), dtype=np.int32), n)), y=tensor(data.y[chunk]),
            edge_index=tensor(pair[:, use]), distance=tensor(d[use]), ids=data.ids[chunk])
        if model in ("bond", "combined"):
            labels = data.labels[slot]
            b.bond_edges = tensor(pair[:, labels > 0])
            b.bond_type = tensor(labels[labels > 0].astype(np.int32))
        if model in ("angle", "combined"):
            edge, counts, _ = indices(data.angle_ptr, chunk)
            tri, _, _ = indices(data.trips, chunk)
            b.relation_edges = tensor(data.angle_pair[:, edge] + np.repeat(base.astype(np.int32), counts))
            b.triplet2edge = tensor(np.repeat(np.arange(len(edge), dtype=np.int32), data.counts[edge]))
            b.cos_angle = tensor(data.cos[tri, None])
            b.triplet_weight = tensor(data.taper[tri, None])
        yield b


def loader(data, spec, split, limit, epoch=0):
    """计时对照使用官方加载器，缓存模型均按种子加轮次打乱训练样本。"""
    import jittor as jt
    rows = getattr(data, split)[:limit]
    train = split == "train"
    if spec.model == "online":
        from jittor_geometric.dataloader import DataLoader
        return DataLoader(data.dataset[jt.array(np.asarray(rows, dtype=np.int64))],
                          batch_size=spec.batch_size(train), shuffle=train)
    if train:
        rows = np.random.default_rng(SEED + epoch).permutation(rows)
    return batches(data, rows, spec.batch_size(train), spec.model)


def get_data(root, spec):
    data = load(root)
    if spec.model == "online":
        from jittor_geometric.datasets import QM9
        from jittor_geometric.transforms import NormalizeFeatures
        data.dataset = QM9(str(root), transform=NormalizeFeatures())
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "stats"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.data)
    print(json.dumps(statistics(load(args.data)), indent=2))
