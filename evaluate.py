"""加载单个最佳权重，保存逐分子预测和测试 MAE。"""

import numpy as np

from config import SEED, TARGETS, Spec, parser_for
from utils import setup_device, read_json, save_npz, write_json
from utils.dataset import get_data, loader
from utils.metrics import mae_eV, timed


def restore(model, path):
    """严格核对键名和形状，防止用另一种模型的权重做评测。"""
    expected = model.state_dict()
    with np.load(path, allow_pickle=False) as arrays:
        if set(expected) != set(arrays.files):
            raise ValueError(f"{path}: wrong architecture")
        params = {k: arrays[k] for k in expected}
    for key, value in params.items():
        if tuple(expected[key].shape) != value.shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid tensor {key} in {path}")
    model.load_state_dict(params)


def predict(net, spec, batches):
    """验证集和测试集共用推理路径。先拼接所有分子，避免末批不足时影响均值。"""
    import jittor as jt
    from models import forward

    net.eval()
    predictions, labels, ids = [], [], []
    with jt.no_grad():
        for batch in batches:
            pred, ref = forward(net, spec, batch)
            predictions.append(pred.numpy().reshape(-1, len(spec.names)).copy())
            labels.append(ref.numpy().reshape(-1, len(spec.names)).copy())
            ids.append(batch.idx.numpy().ravel().copy() if spec.model == "online" else batch.ids)
    p, y = np.concatenate(predictions), np.concatenate(labels)
    return mae_eV(p, y), dict(ids=np.concatenate(ids), pred=p, truth=y)


def evaluate(spec, root, folder, weights=None, limit=None):
    """weights 指向随附的 NPZ 目录。省略时使用本次训练中验证最优的参数。"""
    import jittor as jt
    from models import build

    if weights:
        if (folder / "config.json").exists():
            raise ValueError("Use a separate --out for released weights")
        checkpoint = weights / (spec.name + ".npz")
    else:
        cfg = read_json(folder / "config.json")
        if cfg["limit"] != limit or not (folder / "train.json").exists():
            raise ValueError("Need a completed run with the same --limit")
        checkpoint = folder / "best.npz"
    data = get_data(root, spec)
    jt.set_global_seed(SEED)
    net = build(spec)
    restore(net, checkpoint)
    params = sum(int(np.prod(v.shape)) for v in net.parameters() if not v.is_stop_grad())
    if spec.model == "online":
        # 第 2.4 节的官方示例在计时前预热一批。
        predict(net, spec, [next(iter(loader(data, spec, "test", limit)))])
    (mae, arrays), seconds = timed(lambda: predict(net, spec, loader(data, spec, "test", limit)))

    expected = data.test[:limit]
    np.testing.assert_array_equal(arrays["ids"], data.ids[expected])
    cols = [TARGETS.index(k) for k in spec.names]
    np.testing.assert_array_equal(arrays["truth"], data.y[expected][:, cols])
    folder.mkdir(parents=True, exist_ok=True)
    save_npz(folder / "predictions.npz", arrays)
    result = dict(targets=list(spec.names), n=len(expected), mae_meV=(mae * 1000).tolist(),
                  parameters=params, inference_s=seconds, source=checkpoint.name)
    write_json(folder / "test.json", result)
    print(spec.name, result, flush=True)
    return result


if __name__ == "__main__":
    args = parser_for("evaluate").parse_args()
    spec = Spec(args.model, args.target, args.weight)
    setup_device(args.device)
    evaluate(spec, args.data, args.out / spec.name, args.weights, args.limit)
