"""第 2、3 节公用的空间图、化学键和三元组索引。仅缓存与模型参数无关的几何量。"""
import numpy as np

from config import ANGLE_CUTOFF, BACKBONE


def pointer(counts):
    return np.r_[np.int64(0), np.cumsum(counts, dtype=np.int64)]


def indices(ptr, rows):
    """按分子的起止指针展开行号，同时返回各分子的长度和批内起点。"""
    sizes = ptr[rows + 1] - ptr[rows]
    starts = sizes.cumsum() - sizes
    return np.arange(sizes.sum()) + np.repeat(ptr[rows] - starts, sizes), sizes, starts


def angles(pos, src, dst, lengths):
    """给每条成键边 j→i 配对其余的 k→i，得到 cos θ 和两条键的平滑权重乘积。"""
    order = np.lexsort((src, dst))
    j, i, d = src[order], dst[order], lengths[order]
    degree = np.bincount(i, minlength=len(pos))
    counts = degree[i] - 1
    valid = np.flatnonzero(counts)
    target = np.repeat(valid, counts[valid])
    # 跳过 j 自身。度为 1 的中心没有可用三元组。
    first = (degree.cumsum() - degree)[i[target]]
    rank = np.arange(len(target)) - np.repeat(pointer(counts)[:-1], counts)
    partner = first + rank + (first + rank >= target)
    unit = (pos[j] - pos[i]) / d[:, None]
    cos = np.einsum("ij,ij->i", unit[target], unit[partner]).clip(-1, 1)
    taper = 0.5 * (1 + np.cos(np.pi * np.minimum(d / ANGLE_CUTOFF, 1.)))
    return order[valid], counts[valid], cos, taper[target] * taper[partner]


def geometry(ds, nodes, pos):
    """在分子内用局部编号建边，组批时再加上各分子的节点偏移。"""
    n = np.diff(nodes)
    if np.any(n <= 0) or n.max() - 1 > BACKBONE["max_num_neighbors"]:
        raise ValueError("Expected a nonbinding neighbor cap for QM9")
    # 同样大小的分子共用有向边模板，按源原子排序并去掉自环。
    edges = pointer(n * (n - 1))
    pair = np.empty((2, edges[-1]), np.int32)
    dist = np.empty(edges[-1], np.float32)
    for size in np.unique(n):
        u, v = np.where(~np.eye(size, dtype=bool))
        group = np.flatnonzero(n == size)
        for start in range(0, len(group), 1024):
            rows = group[start:start + 1024]
            off = nodes[rows, None]
            idx = edges[rows, None] + np.arange(len(u))
            pair[0, idx], pair[1, idx] = u, v
            dist[idx] = np.linalg.norm(pos[off + u] - pos[off + v], axis=-1)

    # 空间边按源原子连续存放，跳过自环后，终点在源原子右侧时索引减一。
    bond_ptr = ds.slices["edge_index"].numpy().ravel()
    row = np.repeat(np.arange(len(n)), np.diff(bond_ptr))
    src, dst = ds.data.edge_index.numpy()
    attr = ds.data.edge_attr.numpy()
    if attr.shape != (len(row), 4) or not np.all((attr == 1).sum(1) == 1):
        raise ValueError("Expected one-hot QM9 bond types")
    slots = edges[row] + src * (n[row] - 1) + dst - (dst > src)
    labels = np.zeros(len(dist), dtype=np.uint8)
    labels[slots] = attr.argmax(1) + 1
    np.testing.assert_array_equal(pair[:, slots], [src, dst])
    if np.count_nonzero(labels) != len(row) or np.any(dist[slots] > BACKBONE["cutoff"]):
        raise ValueError("Duplicate or truncated bonds")

    # 只有成键原子参与构角，空间距离仍用于全部邻居。
    loc = np.flatnonzero(labels)
    src, dst = pair[:, loc]
    base = np.repeat(nodes[:-1], np.diff(bond_ptr))
    selected, counts, cos, taper = angles(pos, src + base, dst + base, dist[loc])
    # 角度按接收原子分组。分别保存每个分子的目标边和三元组起止位置。
    active = np.searchsorted(edges[1:], loc[selected], side="right")
    angle_ptr = pointer(np.bincount(active, minlength=len(n)))
    trips = pointer(np.bincount(active, weights=counts, minlength=len(n)).astype(np.int64))
    return dict(edges=edges, pair=pair, dist=dist, labels=labels,
                angle_ptr=angle_ptr, trips=trips, angle_pair=pair[:, loc[selected]],
                counts=counts.astype(np.int32), cos=cos.astype(np.float32),
                taper=taper.astype(np.float32))
