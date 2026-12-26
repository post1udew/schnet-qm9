"""第 4 节　共享主干、任务分支、双轨道模型以及配对的独立对照。"""
import jittor as jt
from jittor import nn

from config import SHARED_DEPTH, TARGETS
from .schnet import DistanceNet, stabilize


class JointNet(nn.Module):
    def __init__(self, bases, variant):
        layers = len(bases[0].interactions)
        depth = layers if variant == "shared" else SHARED_DEPTH
        self.dual = variant == "orbital"
        base = bases[0]
        self.embedding = base.embedding
        self.distance_expansion = base.distance_expansion
        self.readout = base.readout
        self.shared = nn.ModuleList([base.interactions[i] for i in range(depth)])
        self.private = nn.ModuleList([
            nn.ModuleList([m.interactions[i] for i in range(depth, layers)]) for m in bases])
        self.heads = nn.ModuleList([nn.Sequential(m.lin1, m.act, m.lin2) for m in bases])

    def execute(self, b):
        h = self.embedding(b.z)
        radial = self.distance_expansion(b.distance)
        for block in self.shared:
            h = h + block(h, b.edge_index, b.distance, radial)
        scores = []
        for layers, head in zip(self.private, self.heads):
            # 每个任务从同一份共享表示出发，分支之间不串联。
            task = h
            for block in layers:
                task = task + block(task, b.edge_index, b.distance, radial)
            scores.append(head(task))
        out = self.readout(jt.concat(scores, dim=1), b.batch, dim=0)
        if self.dual:
            # 先对同一分子的原子贡献取均值，再用 LUMO 减 HOMO。
            return jt.concat([out, out[:, 1:2] - out[:, 0:1]], dim=1)
        return out


def paired_model(spec):
    """同一份初始主干、独立的任务头。重置顺序与正式实验保持一致。"""
    bases = [DistanceNet() for _ in TARGETS]
    initial = {k: v.numpy().copy() for k, v in bases[0].state_dict().items()}
    for base in bases[1:]:
        # Jittor 延迟执行随机初始化，先按原顺序读取所有张量，再覆盖共享初值。
        params = {k: v.numpy().copy() for k, v in base.state_dict().items()}
        for k in params:
            if not k.startswith(("lin1.", "lin2.")):
                params[k] = initial[k]
        base.load_state_dict(params)
    for base in bases:
        stabilize(base)
    if spec.model == "independent":
        return bases[TARGETS.index(spec.target)]
    return JointNet(bases[:2] if spec.model == "orbital" else bases, spec.model)


def loss(pred, truth, spec):
    """第 4.2 节的损失，单目标退化为 MSE。双轨道的 α=0 只关闭能隙监督。"""
    if spec.model == "orbital":
        terms = ((pred - truth)**2).mean(dim=0)
        if spec.weight == 0:
            return terms[:2].mean()
        return (terms[0] + terms[1] + spec.weight * terms[2]) / (2 + spec.weight)
    objective = ((pred - truth)**2).mean()
    if spec.model == "branched" and spec.weight:
        # 三头的一致性项只比较预测量，双轨道的监督项比较预测差和真实能隙。
        residual = pred[:, 2] - pred[:, 1] + pred[:, 0]
        objective = objective + spec.weight * (residual ** 2).mean()
    return objective
