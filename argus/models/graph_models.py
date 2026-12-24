"""Sparse directed PyG layers and finite-history temporal context."""

from collections import deque
from collections.abc import Sequence
from time import perf_counter

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from argus.config import Experiment, HARDWARE
from argus.data.adapters.elliptic import Elliptic
from argus.graph import Snapshot, snapshots, to_pyg
from argus.models.native_graph import GAT, GCN, SAGE, TensorGraph


class SnapshotNetwork(nn.Module):
    def __init__(self, kind: str, input_width: int, hidden: int, backend: str = "pyg",
                 anomaly_branch: bool = False, temporal_interaction: bool = False):
        super().__init__()
        if backend == "pyg":
            from torch_geometric.nn import GATConv, GCNConv, SAGEConv

            layers = {"gcn": GCNConv, "sage": SAGEConv, "gat": GATConv}
        else:
            layers = {"gcn": GCN, "sage": SAGE, "gat": GAT}
        convolution = layers[{"temporal": "gcn", "fusion": "gcn"}.get(kind, kind)]
        self.kind = kind
        self.anomaly_branch = anomaly_branch
        self.temporal_interaction = temporal_interaction
        self.first = convolution(input_width, hidden)
        self.second = convolution(hidden, hidden)
        if kind in {"temporal", "fusion"}:
            self.temporal = nn.GRU(hidden, hidden, batch_first=True)
        if kind == "fusion":
            self.features = nn.Linear(input_width, hidden)
        width = hidden * {"temporal": 2, "fusion": 3}.get(kind, 1)
        self.head = nn.Linear(width + int(anomaly_branch), 1)

    def encode(self, graph: TensorGraph) -> torch.Tensor:
        h = self.first(graph.x, graph.edge_index).relu()
        h = F.dropout(h, p=0.15, training=self.training)
        return self.second(h, graph.edge_index).relu()

    def forward(self, graph: TensorGraph, history: Sequence[TensorGraph]) -> torch.Tensor:
        h = self.encode(graph)
        components = [h]
        if self.kind in {"temporal", "fusion"}:
            if history:
                sequence = torch.stack([self.encode(old).mean(dim=0) for old in history])
                _, state = self.temporal(sequence.unsqueeze(0))
                context = state[0].expand(len(h), -1)
            else:
                context = torch.zeros_like(h)
            if self.temporal_interaction:
                components[0] = h * (1 + context.tanh())
            components.append(context)
        if self.kind == "fusion":
            components.append(self.features(graph.x).relu())
        if self.anomaly_branch:
            # Squared standardized-feature distance to the training centroid.
            components.append(torch.log1p(graph.x.square().mean(dim=1, keepdim=True)))
        return self.head(torch.cat(components, dim=1)).squeeze(1)


def _device(config: Experiment) -> torch.device:
    profile = HARDWARE[config.profile]
    if profile.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA profile selected and PyTorch CUDA is unavailable. Choose cpu_smoke explicitly.")
    return torch.device(profile.device)


def graph_input(snap: Snapshot, x: np.ndarray, config: Experiment, device: torch.device) -> TensorGraph:
    if len(snap.rows) > HARDWARE[config.profile].max_snapshot_nodes:
        raise ValueError(f"Snapshot {snap.step} exceeds the configured node capacity")
    if config.max_incoming_edges is not None:
        snap = Snapshot(snap.step, snap.rows, bounded_edges(snap, config.max_incoming_edges, config.seed))
    if config.graph_backend == "pyg":
        return to_pyg(snap, x).to(device)
    return TensorGraph(torch.from_numpy(x[snap.rows]), torch.from_numpy(snap.edges)).to(device)


def bounded_edges(snapshot: Snapshot, cap: int, seed: int) -> np.ndarray:
    """Choose up to cap observed incoming edges per node with a snapshot-local RNG."""
    edges = snapshot.edges
    if not edges.size:
        return edges
    rng = np.random.default_rng(np.random.SeedSequence([seed, snapshot.step]))
    order = np.lexsort((rng.random(edges.shape[1]), edges[1]))
    targets = edges[1, order]
    positions = np.arange(len(targets))
    starts = np.maximum.accumulate(np.where(np.r_[True, targets[1:] != targets[:-1]], positions, 0))
    return edges[:, np.sort(order[positions - starts < cap])]


def _pretrain(model, train, features, config, device) -> list[dict]:
    decoder = nn.Linear(HARDWARE[config.profile].hidden, features.shape[1]).to(device)
    optimizer = torch.optim.AdamW([*model.first.parameters(), *model.second.parameters(),
                                   *decoder.parameters()], lr=0.003)
    history = []
    for epoch in range(config.pretrain_epochs):
        total = torch.zeros((), device=device)
        for snapshot in train:
            graph = graph_input(snapshot, features, config, device)
            target = graph.x
            mask = torch.rand_like(target) < 0.25
            mask[0, 0] = True
            graph.x = target.masked_fill(mask, 0.0)
            optimizer.zero_grad(set_to_none=True)
            error = (decoder(model.encode(graph)) - target).square()
            loss = (error * mask).sum() / mask.sum()
            loss.backward()
            optimizer.step()
            total += loss.detach()
        mean_loss = float(total / len(train))
        if not np.isfinite(mean_loss):
            raise RuntimeError("Nonfinite masked feature pretraining loss")
        history.append({"phase": "masked_feature_pretraining", "epoch": epoch + 1, "loss": mean_loss})
    return history


def fit(
    config: Experiment, data: Elliptic, x: np.ndarray, observed_train: np.ndarray,
    labeled_train: np.ndarray,
) -> tuple[SnapshotNetwork, StandardScaler, list[dict]]:
    profile = HARDWARE[config.profile]
    device = _device(config)
    torch.manual_seed(config.seed)
    torch.set_num_threads(profile.threads)
    scaler = StandardScaler().fit(x[observed_train])
    standardized = scaler.transform(x)
    model = SnapshotNetwork(config.model, x.shape[1], profile.hidden, config.graph_backend,
                            config.anomaly_branch, config.temporal_interaction).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    ratio = np.count_nonzero(data.labels[labeled_train] == 0) / np.count_nonzero(
        data.labels[labeled_train] == 1
    )
    weight = torch.tensor(ratio if config.loss != "unweighted" else 1.0,
                          dtype=torch.float32, device=device)
    train = list(snapshots(data, cutoff=int(data.steps[observed_train].max())))
    use_history = config.model in {"temporal", "fusion"}
    training_history = _pretrain(model, train, standardized, config, device) if config.pretrain_epochs else []
    for epoch in range(config.epochs):
        model.train()
        previous: deque[TensorGraph] = deque(maxlen=profile.history if use_history else 0)
        total_loss, total_count = 0.0, 0
        for snapshot in train:
            current = graph_input(snapshot, standardized, config, device)
            known = labeled_train[snapshot.rows]
            if np.any(known):
                mask = torch.as_tensor(known, device=device)
                targets = torch.as_tensor(data.labels[snapshot.rows][known], device=device,
                                          dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                logits = model(current, tuple(previous))[mask]
                point_loss = F.binary_cross_entropy_with_logits(
                    logits, targets, pos_weight=weight, reduction="none"
                )
                if config.loss == "focal":
                    correct = torch.where(targets == 1, logits.sigmoid(), (-logits).sigmoid())
                    point_loss = point_loss * (1 - correct).square()
                loss = point_loss.mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite graph training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                total_loss += float(point_loss.detach().sum())
                total_count += int(mask.sum())
            previous.append(current)
        training_history.append({"epoch": epoch + 1, "loss": total_loss / total_count})
    return model.eval(), scaler, training_history


@torch.inference_mode()
def score(
    model: SnapshotNetwork, scaler: StandardScaler, config: Experiment, data: Elliptic,
    x: np.ndarray, *, cutoff: int = 49,
) -> tuple[np.ndarray, list[float]]:
    device = next(model.parameters()).device
    standardized = scaler.transform(x)
    result = np.full(len(x), np.nan, dtype=np.float64)
    latencies = []
    use_history = config.model in {"temporal", "fusion"}
    previous: deque[TensorGraph] = deque(maxlen=HARDWARE[config.profile].history if use_history else 0)
    model.eval()
    for snapshot in snapshots(data, cutoff=cutoff):
        started = perf_counter()
        current = graph_input(snapshot, standardized, config, device)
        result[snapshot.rows] = model(current, tuple(previous)).sigmoid().cpu().numpy()
        latencies.append(perf_counter() - started)
        previous.append(current)
    return result, latencies
