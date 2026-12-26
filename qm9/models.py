"""SchNet for the two separate studies. All targets are in eV."""
import jittor as jt
from jittor import nn
from jittor_geometric.nn import SchNet
from jittor_geometric.nn.aggr import SumAggregation

from .protocol import TARGETS, JOINT

BACKBONE = dict(hidden_channels=128, num_filters=128, num_interactions=6,
                num_gaussians=50, cutoff=10., max_num_neighbors=32, readout="add")


class MolecularMean(nn.Module):
    """The installed scatter mean can return sums. Divide explicitly for each molecule."""
    def __init__(self):
        self.pool = SumAggregation()

    def execute(self, x, index, dim=0):
        count = self.pool(jt.ones_like(x).stop_grad(), index, dim=dim)
        return self.pool(x, index, dim=dim) / count


class StableActivation(nn.Module):
    def execute(self, x):
        return nn.softplus(x) - 0.6931471805599453


def stabilize(model):
    # Same shifted softplus, using the thresholded implementation for large inputs.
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

    def execute(self, b):
        h = self.embedding(b.z)
        # The 50 offset values are Jittor parameters shared by all six layers.
        radial = self.distance_expansion(b.distance)
        for block in self.interactions:
            h = h + block(h, b.edge_index, b.distance, radial)
        scores = self.lin2(self.act(self.lin1(h)))
        return self.readout(scores, b.batch, dim=0).view(-1)


def sum_rows(x, index, size):
    """Sum triplets into edges or directed edges into their receiving atoms."""
    return x.reindex_reduce("add", [size, x.shape[1]], ["@e0(i0)", "i1"], extras=[index])


class ChemicalNet(DistanceNet):
    def __init__(self, variant):
        super().__init__()
        stabilize(self)
        self.use_angles = variant in ("angle", "combined")
        self.use_bonds = variant in ("bond", "combined")
        if self.use_angles:
            self.encoder = nn.Sequential(nn.Linear(8, 32), StableActivation(), nn.Linear(32, 32))
        for block in self.interactions:
            # Retain the parameter layout of the single-branch and joint checkpoints.
            block.relation_linear = nn.Linear(128, 128, bias=False)
            if self.use_angles and self.use_bonds:
                block.bond_linear = nn.Linear(128, 128, bias=False)
            if self.use_bonds:
                block.type_weights = jt.ones((4, 128))
            if self.use_angles:
                block.angle_filter = nn.Sequential(nn.Linear(32, 64), StableActivation(),
                                                    nn.Linear(64, 128))

    def encode_angles(self, b):
        centers = jt.linspace(-1., 1., 8).stop_grad()
        scaled = (b.cos_angle - centers) / (2. / 7)
        features = self.encoder(jt.exp(-0.5 * scaled ** 2)) * b.triplet_weight
        return sum_rows(features, b.triplet2edge, b.relation_edges.shape[1])

    def execute(self, b):
        h = self.embedding(b.z)
        radial = self.distance_expansion(b.distance)
        angles = self.use_angles and b.relation_edges.shape[1] > 0
        if angles:
            context = self.encode_angles(b)
        for block in self.interactions:
            # Expose the intermediate sum in JittorGeometric CFConv before its lin2.
            conv = block.conv
            cutoff = 0.5 * (jt.cos(b.distance * 3.141592653589793 / conv.cutoff) + 1.)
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
            # One common output projection and a single residual update per layer.
            h = h + block.lin(block.act(conv.lin2(m)))
        scores = self.lin2(self.act(self.lin1(h)))
        return self.readout(scores, b.batch, dim=0).view(-1)


class JointNet(nn.Module):
    def __init__(self, bases, variant):
        depth = 6 if variant == "shared" else 4
        self.dual = variant == "orbital"
        base = bases[0]
        self.embedding = base.embedding
        self.distance_expansion = base.distance_expansion
        self.readout = base.readout
        self.shared = nn.ModuleList([base.interactions[i] for i in range(depth)])
        self.private = nn.ModuleList([
            nn.ModuleList([m.interactions[i] for i in range(depth, 6)]) for m in bases])
        self.heads = nn.ModuleList([nn.Sequential(m.lin1, m.act, m.lin2) for m in bases])

    def execute(self, b):
        h = self.embedding(b.z)
        radial = self.distance_expansion(b.distance)
        for block in self.shared:
            h = h + block(h, b.edge_index, b.distance, radial)
        scores = []
        for layers, head in zip(self.private, self.heads):
            task = h
            for block in layers:
                task = task + block(task, b.edge_index, b.distance, radial)
            scores.append(head(task))
        out = self.readout(jt.concat(scores, dim=1), b.batch, dim=0)
        if self.dual:
            return jt.concat([out, out[:, 1:2] - out[:, 0:1]], dim=1)
        return out


def build(spec):
    if spec.model == "online":
        return SchNet(**BACKBONE)
    if spec.model in ("distance", "sum", "mean"):
        return DistanceNet(mean=spec.model != "sum")
    if spec.model not in JOINT + ("independent",):
        return ChemicalNet(spec.model)

    # Each task starts with a separate head but identical copies of the encoder.
    # Copy the arrays, not references, so that private parameters can diverge.
    bases = [DistanceNet() for _ in TARGETS]
    initial = {k: v.numpy().copy() for k, v in bases[0].state_dict().items()}
    for base in bases[1:]:
        # Materialize all initial tensors in the original order before replacing
        # the trunk. Jittor evaluates random initializers lazily.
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
    """Train in eV². Even for a dual head, keep the original Gap label for validation."""
    if spec.model == "orbital":
        terms = ((pred - truth)**2).mean(dim=0)
        if spec.weight == 0:
            return terms[:2].mean()
        return (terms[0] + terms[1] + spec.weight * terms[2]) / (2 + spec.weight)
    objective = ((pred - truth)**2).mean()
    if spec.model == "branched" and spec.weight:
        objective = objective + spec.weight * ((pred[:, 2] - pred[:, 1] + pred[:, 0])**2).mean()
    return objective
