"""第 2 节　保留 JittorGeometric SchNet 的交互层和参数名，支持缓存边与分子均值。"""
import jittor as jt
from jittor import nn
from jittor_geometric.nn import SchNet
from jittor_geometric.nn.aggr import SumAggregation

from config import BACKBONE


class MolecularMean(nn.Module):
    """按分子先求和再除以原子数，避免不同版本的 mean 归约行为不一致。"""
    def __init__(self):
        self.pool = SumAggregation()

    def execute(self, x, index, dim=0):
        count = self.pool(jt.ones_like(x).stop_grad(), index, dim=dim)
        return self.pool(x, index, dim=dim) / count


class StableActivation(nn.Module):
    def execute(self, x):
        return nn.softplus(x) - 0.6931471805599453


def stabilize(model):
    """结构增强与配对实验使用数值稳定的平移 Softplus，避免大输入的指数溢出。"""
    model.act = StableActivation()
    for block in model.interactions:
        block.act = StableActivation()
        block.mlp.add_module("1", StableActivation())
    return model


class DistanceNet(SchNet):
    def __init__(self, mean=True):
        super().__init__(**BACKBONE)
        if mean:
            self.readout = MolecularMean()

    def atomic_readout(self, h, batch):
        """把每个原子的 128 维特征投影为一个贡献值，再按分子聚合。"""
        scores = self.lin2(self.act(self.lin1(h)))
        return self.readout(scores, batch, dim=0).view(-1)

    def execute(self, b):
        h = self.embedding(b.z)
        # 距离固定，50 个高斯中心参与优化，六层共享同一次径向展开。
        radial = self.distance_expansion(b.distance)
        for block in self.interactions:
            h = h + block(h, b.edge_index, b.distance, radial)
        return self.atomic_readout(h, b.batch)
