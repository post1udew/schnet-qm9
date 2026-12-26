"""第 3 节　化学结构增强。在每层的输出投影前融合距离、键型和键角消息。"""
from math import pi

import jittor as jt
from jittor import nn

from config import ANGLE_BASIS, ANGLE_DIM
from .schnet import DistanceNet, StableActivation, stabilize


def sum_rows(x, index, size):
    """按索引求和。角度先汇入有向边，再由有向边汇入接收原子。"""
    return x.reindex_reduce("add", [size, x.shape[1]], ["@e0(i0)", "i1"], extras=[index])


class ChemicalNet(DistanceNet):
    def __init__(self, variant):
        super().__init__()
        stabilize(self)
        hidden, channels = self.hidden_channels, self.num_filters
        self.use_angles = variant in ("angle", "combined")
        self.use_bonds = variant in ("bond", "combined")
        if self.use_angles:
            self.encoder = nn.Sequential(
                nn.Linear(ANGLE_BASIS, ANGLE_DIM), StableActivation(), nn.Linear(ANGLE_DIM, ANGLE_DIM)
            )
        for block in self.interactions:
            # 单分支使用 relation_linear。联合增强时该层用于键角，键型使用独立投影。
            block.relation_linear = nn.Linear(hidden, channels, bias=False)
            if self.use_angles and self.use_bonds:
                block.bond_linear = nn.Linear(hidden, channels, bias=False)
            if self.use_bonds:
                block.type_weights = jt.ones((4, channels))
            if self.use_angles:
                block.angle_filter = nn.Sequential(
                    nn.Linear(ANGLE_DIM, 64), StableActivation(), nn.Linear(64, channels)
                )

    def encode_angles(self, b):
        """固定目标边 j→i，对其余成键邻居 k 的角度响应加权求和。"""
        centers = jt.linspace(-1., 1., ANGLE_BASIS).stop_grad()
        scaled = (b.cos_angle - centers) / (2. / (ANGLE_BASIS - 1))
        features = self.encoder(jt.exp(-0.5 * scaled ** 2)) * b.triplet_weight
        return sum_rows(features, b.triplet2edge, b.relation_edges.shape[1])

    def execute(self, b):
        h = self.embedding(b.z)
        radial = self.distance_expansion(b.distance)
        angles = self.use_angles and b.relation_edges.shape[1] > 0
        if angles:
            context = self.encode_angles(b)
        for block in self.interactions:
            # 复用 CFConv 的传播算子，先取距离消息，暂缓执行输出投影。
            conv = block.conv
            cutoff = 0.5 * (jt.cos(b.distance * pi / conv.cutoff) + 1.)
            weights = conv.nn(radial) * cutoff.view(-1, 1)
            m = conv.propagate(b.edge_index, x=conv.lin1(h), W=weights)
            if angles:
                src, dst = b.relation_edges
                msg = block.relation_linear(h)[src] * block.angle_filter(context)
                m = m + sum_rows(msg, dst, len(h))
            if self.use_bonds and b.bond_edges.shape[1]:
                src, dst = b.bond_edges
                project = block.bond_linear if self.use_angles else block.relation_linear
                msg = project(h)[src] * block.type_weights[b.bond_type - 1]
                m = m + sum_rows(msg, dst, len(h))
            # 三路消息汇总后只做一次输出投影和残差更新。
            h = h + block.lin(block.act(conv.lin2(m)))
        return self.atomic_readout(h, b.batch)
