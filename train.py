"""第 2–4 节共用的训练流程。验证集决定权重，测试集留给 evaluate.py。"""
import random

import numpy as np

from config import SEED, Spec, parser_for
from evaluate import predict
from utils import setup_device, save_npz, write_json
from utils.dataset import get_data, loader
from utils.metrics import Memory, score, timed


def seed():
    import jittor as jt
    random.seed(SEED)
    np.random.seed(SEED)
    jt.set_global_seed(SEED)


def update(net, spec, batches, opt):
    """完整遍历一轮，按分子数加权统计损失。"""
    from models import forward
    from models.multitask import loss

    net.train()
    total = count = 0
    for batch in batches:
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


def train(spec, root, folder, epochs, limit):
    import jittor as jt
    from models import build

    data = get_data(root, spec)
    cfg = spec.settings()
    cfg.update(limit=limit, epochs=epochs, jittor=jt.__version__,
               device="cuda" if jt.flags.use_cuda else "cpu")
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "config.json", cfg)
    seed()
    if spec.model == "online":
        # 计时前预热一次前向和反向，再重置模型、优化器和随机种子。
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
                save_npz(folder / "best.npz", {k: v.numpy() for k, v in net.state_dict().items()})
            history.append(dict(epoch=epoch, loss_eV2=objective, valid_eV=mae.tolist(),
                                score=metric, train_s=train_s, val_s=val_s))
            print(spec.name, epoch, "validation meV", mae * 1000, "best", best_epoch, flush=True)
            if spec.patience and epoch - best_epoch >= spec.patience:
                break
    write_json(folder / "history.json", history)
    write_json(folder / "train.json", dict(
        epochs=epoch, best_epoch=best_epoch, score=best, peak_MiB=monitor.peak,
        train_s=sum(r["train_s"] for r in history), val_s=sum(r["val_s"] for r in history)))


if __name__ == "__main__":
    parser = parser_for("train")
    args = parser.parse_args()
    spec = Spec(args.model, args.target, args.weight)
    if args.epochs and args.epochs > spec.epochs:
        parser.error(f"Maximum for {spec.model} is {spec.epochs} epochs")
    setup_device(args.device)
    train(spec, args.data, args.out / spec.name, args.epochs or spec.epochs, args.limit)
