"""One immutable QM9 split and molecule-local geometry shared by all experiments."""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import numpy as np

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
    """Use the same preprocessed QM9 release even if other RDKit versions exist."""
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


def pointer(counts):
    return np.r_[np.int64(0), np.cumsum(counts, dtype=np.int64)]


def indices(ptr, rows):
    """Gather variable-length molecule slices without looping over atoms."""
    sizes = ptr[rows+1] - ptr[rows]
    starts = sizes.cumsum() - sizes
    return np.arange(sizes.sum()) + np.repeat(ptr[rows]-starts, sizes), sizes, starts


def angles(pos, src, dst, lengths):
    """Group incoming chemical edges by center. Each edge j→i has degree(i)−1 partners."""
    order = np.lexsort((src, dst))
    j, i, d = src[order], dst[order], lengths[order]
    degree = np.bincount(i, minlength=len(pos))
    counts = degree[i] - 1
    valid = np.flatnonzero(counts)
    target = np.repeat(valid, counts[valid])
    # Skip the target itself when enumerating k→i. A terminal center receives no angle.
    first = (degree.cumsum() - degree)[i[target]]
    rank = np.arange(len(target)) - np.repeat(pointer(counts)[:-1], counts)
    partner = first + rank + (first + rank >= target)
    unit = (pos[j] - pos[i]) / d[:, None]
    cos = np.einsum("ij,ij->i", unit[target], unit[partner]).clip(-1, 1)
    taper = 0.5 * (1 + np.cos(np.pi * np.minimum(d / 3., 1.)))
    return order[valid], counts[valid], cos, taper[target] * taper[partner]


def cache_geometry(ds, folder):
    ids = ds.data.idx.numpy().ravel().copy()
    split = {k: v.numpy().copy() for k, v in ds.get_idx_split(seed=42).items()}
    verify(dict(ids=ids, **split))
    pos = ds.data.pos.numpy().astype(np.float32)
    z = ds.data.z.numpy().ravel().astype(np.int32)
    y = ds.data.y.numpy()[:, 2:5].copy()
    nodes = ds.slices["pos"].numpy().ravel().astype(np.int64)
    n = np.diff(nodes)
    if n.max() > 33 or np.any(n <= 0) or not np.isfinite(y).all():
        raise ValueError("Unexpected QM9 molecule size or label")
    # Directed, source-major, diagonal omitted. For this release the cap of 32 never binds.
    edges = pointer(n * (n-1))
    pair = np.empty((2, edges[-1]), np.int32)
    dist = np.empty(edges[-1], np.float32)
    for size in np.unique(n):
        u, v = np.where(~np.eye(size, dtype=bool))
        group = np.flatnonzero(n == size)
        for start in range(0, len(group), 1024):
            rows = group[start:start+1024]
            off = nodes[rows, None]
            idx = edges[rows, None] + np.arange(len(u))
            pair[0, idx], pair[1, idx] = u, v
            dist[idx] = np.linalg.norm(pos[off+u] - pos[off+v], axis=-1)

    # Convert the one-hot QM9 bond table to a label for each directed pair.
    bond_ptr = ds.slices["edge_index"].numpy().ravel()
    row = np.repeat(np.arange(len(ids)), np.diff(bond_ptr))
    src, dst = ds.data.edge_index.numpy()
    attr = ds.data.edge_attr.numpy()
    if attr.shape != (len(row), 4) or not np.all((attr == 1).sum(1) == 1):
        raise ValueError("Expected one-hot QM9 bond types")
    slots = edges[row] + src * (n[row]-1) + dst - (dst > src)
    labels = np.zeros(len(dist), dtype=np.uint8)
    labels[slots] = attr.argmax(1)+1
    np.testing.assert_array_equal(pair[:, slots], [src, dst])
    if np.count_nonzero(labels) != len(row) or np.any(dist[slots] > 10):
        raise ValueError("Duplicate or truncated bonds")

    # Reuse only fixed geometry. Learned radial centers and angle encoders stay in the model.
    loc = np.flatnonzero(labels)
    src, dst = pair[:, loc]
    base = np.repeat(nodes[:-1], np.diff(bond_ptr))
    selected, counts, cos, taper = angles(pos, src+base, dst+base, dist[loc])
    # selected is in receiver order within each molecule. Map it back to molecule rows.
    active = np.searchsorted(edges[1:], loc[selected], side="right")
    angle_ptr = pointer(np.bincount(active, minlength=len(ids)))
    trips = pointer(np.bincount(active, weights=counts, minlength=len(ids)).astype(np.int64))
    arrays = dict(ids=ids, z=z, y=y, pos=pos, nodes=nodes, edges=edges, pair=pair,
                  dist=dist, labels=labels, angle_ptr=angle_ptr, trips=trips,
                  angle_pair=pair[:, loc[selected]], counts=counts.astype(np.int32),
                  cos=cos.astype(np.float32), taper=taper.astype(np.float32), **split)
    for key, arr in arrays.items():
        np.save(folder / key, arr)


def prepare(root):
    import jittor as jt
    jt.flags.use_cuda = 0
    root.mkdir(parents=True, exist_ok=True)
    folder = root / "geometry"
    if not folder.exists():
        ds = source(root)
        with TemporaryDirectory(dir=root) as tmp:
            cache_geometry(ds, Path(tmp))
            Path(tmp).rename(folder)
    print(json.dumps(statistics(load(root)), indent=2))


def load(root):
    folder = root / "geometry"
    if not folder.is_dir():
        raise FileNotFoundError("Run python -m qm9 prepare first")
    arrays = {f.stem: np.load(f, mmap_mode="r") for f in folder.glob("*.npy")}
    verify(arrays)
    return SimpleNamespace(**arrays)


def statistics(data):
    """Only the training rows contribute to the descriptive statistics."""
    rows = data.train
    spatial = linked = complete = multiple = 0
    for start in range(0, len(rows), 2048):
        slot, size, base = indices(data.edges, rows[start:start+2048])
        mask = data.dist[slot] <= 10
        types = data.labels[slot]
        spatial += int(mask.sum())
        linked += int(np.count_nonzero(types[mask]))
        complete += int(np.logical_and.reduceat(mask, base).sum())
        multiple += int(np.logical_or.reduceat((types == 2) | (types == 3), base).sum())
    h, l, g = data.y[rows].astype(float).T
    return dict(train=len(rows), valid=len(data.valid), test=len(data.test),
                directed_edges=spatial, directed_bonds=linked, fully_connected=complete,
                with_double_or_triple=multiple, gap_residual_meV=1000*np.abs(g-(l-h)).mean())


def batches(data, rows, size, model):
    import jittor as jt

    def tensor(a):
        return jt.array(np.ascontiguousarray(a)).stop_grad()

    for start in range(0, len(rows), size):
        chunk = rows[start:start+size]
        node, n, base = indices(data.nodes, chunk)
        slot, count, _ = indices(data.edges, chunk)
        pair = data.pair[:, slot] + np.repeat(base.astype(np.int32), count)
        d = data.dist[slot]
        use = d <= 10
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
