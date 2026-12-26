"""Training and inference. The only optimization signal comes from the training rows."""
import json
import os
import random
from tempfile import NamedTemporaryFile

import jittor as jt
import numpy as np

from .data import batches, load
from .measurement import Memory, timed
from .models import build, loss
from .protocol import JOINT, TARGETS, score


def seed():
    random.seed(42)
    np.random.seed(42)
    jt.set_global_seed(42)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def save(path, arrays):
    # Write a complete checkpoint before publishing it to another process.
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(f, **arrays)
    os.replace(f.name, path)


def restore(model, path):
    expected = model.state_dict()
    with np.load(path, allow_pickle=False) as arrays:
        if set(expected) != set(arrays.files):
            raise ValueError(f"{path}: wrong architecture")
        params = {k: arrays[k] for k in expected}
    for k, v in params.items():
        if tuple(expected[k].shape) != v.shape or not np.isfinite(v).all():
            raise ValueError(f"Invalid tensor {k} in {path}")
    model.load_state_dict(params)


def loader(data, spec, split, limit, epoch=0):
    """One common split, with identical epoch permutations across cached models."""
    rows = getattr(data, split)[:limit]
    train = split == "train"
    if spec.model == "online":
        from jittor_geometric.dataloader import DataLoader
        return DataLoader(data.dataset[jt.array(np.asarray(rows, dtype=np.int64))],
                          batch_size=8, shuffle=train)
    if train:
        rows = np.random.default_rng(42 + epoch).permutation(rows)
    size = spec.settings()["train_batch" if train else "eval_batch"]
    return batches(data, rows, size, spec.model)


def get_data(root, spec):
    data = load(root)
    if spec.model == "online":
        from jittor_geometric.datasets import QM9
        from jittor_geometric.transforms import NormalizeFeatures
        data.dataset = QM9(str(root), transform=NormalizeFeatures())
    return data


def forward(net, spec, b):
    if spec.model == "online":
        pred = net(b.z, b.pos, b.batch).view(-1)
        ref = b.y[:, 4]
    else:
        pred = net(b)
        ref = b.y if spec.model in JOINT else b.y[:, TARGETS.index(spec.target)]
    if tuple(pred.shape) != tuple(ref.shape):
        raise ValueError("Prediction/target shape mismatch")
    return pred, ref


def update(net, spec, batches_, opt):
    net.train()
    total = count = 0
    for batch in batches_:
        opt.zero_grad()
        pred, truth = forward(net, spec, batch)
        objective = loss(pred, truth, spec)
        value = float(objective.item())
        if not np.isfinite(value):
            raise FloatingPointError(f"Non-finite objective for {spec.name}")
        opt.step(objective)
        total += value * len(truth)
        count += len(truth)
    return total / count


def predict(net, spec, batches_):
    net.eval()
    predictions, labels, ids = [], [], []
    with jt.no_grad():
        for batch in batches_:
            pred, ref = forward(net, spec, batch)
            predictions.append(pred.numpy().reshape(-1, len(spec.names)).copy())
            labels.append(ref.numpy().reshape(-1, len(spec.names)).copy())
            ids.append(batch.idx.numpy().ravel().copy() if spec.model == "online" else batch.ids)
    p, y = np.concatenate(predictions), np.concatenate(labels)
    mae = np.abs(p.astype(float) - y).mean(axis=0)
    if not np.isfinite(mae).all():
        raise FloatingPointError(f"Non-finite MAE for {spec.name}")
    return mae, dict(ids=np.concatenate(ids), pred=p, truth=y)


def train(spec, root, folder, epochs, limit):
    data = get_data(root, spec)
    cfg = spec.settings()
    cfg.update(limit=limit, epochs=epochs, jittor=jt.__version__,
               device="cuda" if jt.flags.use_cuda else "cpu")
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder/"config.json", cfg)
    seed()
    if spec.model == "online":
        # The timed official example warms one batch, then resets model and RNG.
        warm = build(spec)
        update(warm, spec, [next(iter(loader(data, spec, "train", limit)))],
               jt.optim.Adam(warm.parameters(), lr=cfg["lr"]))
        jt.sync_all(True)
        del warm
        jt.gc()
        seed()
    net = build(spec)
    opt = jt.optim.Adam(net.parameters(), lr=cfg["lr"])
    best = float("inf")
    history = []
    with Memory(500) as monitor:
        for epoch in range(1, epochs + 1):
            objective, train_s = timed(lambda: update(
                net, spec, loader(data, spec, "train", limit, epoch), opt))
            (mae, _), val_s = timed(lambda: predict(
                net, spec, loader(data, spec, "valid", limit)))
            metric = score(mae)
            if metric < best:
                best, best_epoch = metric, epoch
                save(folder/"best.npz", {k: v.numpy() for k, v in net.state_dict().items()})
            history.append(dict(epoch=epoch, loss_eV2=objective, valid_eV=mae.tolist(),
                                score=metric, train_s=train_s, val_s=val_s))
            print(spec.name, epoch, "validation meV", mae*1000, "best", best_epoch, flush=True)
            if spec.patience and epoch - best_epoch >= spec.patience:
                break
    write_json(folder/"history.json", history)
    write_json(folder/"train.json", dict(epochs=epoch, best_epoch=best_epoch,
               score=best, peak_MiB=monitor.report()["peak_MiB"],
               train_s=sum(r["train_s"] for r in history),
               val_s=sum(r["val_s"] for r in history)))


def evaluate(spec, root, folder, weights, limit):
    if weights:
        if (folder/"config.json").exists():
            raise ValueError("Use a separate --out for released weights")
        checkpoint = weights / (spec.name + ".npz")
    else:
        cfg = json.loads((folder/"config.json").read_text())
        if cfg["limit"] != limit or not (folder/"train.json").exists():
            raise ValueError("Need a completed run with the same --limit")
        checkpoint = folder/"best.npz"
    data = get_data(root, spec)
    seed()
    net = build(spec)
    restore(net, checkpoint)
    params = sum(int(np.prod(v.shape)) for v in net.parameters() if not v.is_stop_grad())
    if spec.model == "online":
        predict(net, spec, [next(iter(loader(data, spec, "test", limit)))])
    (mae, arrays), seconds = timed(lambda: predict(
        net, spec, loader(data, spec, "test", limit)))
    expected = data.test[:limit]
    np.testing.assert_array_equal(arrays["ids"], data.ids[expected])
    cols = [TARGETS.index(k) for k in spec.names]
    np.testing.assert_array_equal(arrays["truth"], data.y[expected][:, cols])
    folder.mkdir(parents=True, exist_ok=True)
    save(folder/"predictions.npz", arrays)
    result = dict(targets=list(spec.names), n=len(expected), mae_meV=(mae*1000).tolist(),
                  parameters=params, inference_s=seconds, source=checkpoint.name)
    write_json(folder/"test.json", result)
    print(spec.name, result, flush=True)
    return result
