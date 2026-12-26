"""按实验配置选择网络。所有模型使用相同的训练和推理入口。"""
from jittor_geometric.nn import SchNet

from config import BACKBONE, COLUMNS, JOINT, READOUT, TARGETS
from .chemical import ChemicalNet
from .multitask import paired_model
from .schnet import DistanceNet


def build(spec):
    if spec.model == "online":
        return SchNet(**BACKBONE)
    if spec.model in READOUT + ("distance",):
        return DistanceNet(mean=spec.model != "sum")
    if spec.model in JOINT + ("independent",):
        return paired_model(spec)
    return ChemicalNet(spec.model)


def forward(net, spec, batch):
    """在线示例保留 QM9 全部标签，缓存批次只含 HOMO、LUMO 和能隙。"""
    if spec.model == "online":
        pred = net(batch.z, batch.pos, batch.batch).view(-1)
        ref = batch.y[:, COLUMNS.start + TARGETS.index("gap")]
    else:
        pred = net(batch)
        ref = batch.y if spec.model in JOINT else batch.y[:, TARGETS.index(spec.target)]
    if tuple(pred.shape) != tuple(ref.shape):
        raise ValueError("Prediction/target shape mismatch")
    return pred, ref
