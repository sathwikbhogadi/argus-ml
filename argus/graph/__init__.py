"""Observation-time graph views."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from argus.data.adapters.elliptic import Elliptic


@dataclass(frozen=True)
class Snapshot:
    step: int
    rows: np.ndarray
    edges: np.ndarray


def snapshots(data: Elliptic, *, cutoff: int = 49) -> Iterator[Snapshot]:
    """Yield local edge indices and global rows from each visible snapshot."""
    for step in np.unique(data.steps[data.steps <= cutoff]):
        rows = np.flatnonzero(data.steps == step)
        selected = data.edges[:, data.steps[data.edges[0]] == step]
        yield Snapshot(int(step), rows, np.searchsorted(rows, selected))


def to_pyg(snapshot: Snapshot, features: np.ndarray):
    import torch
    from torch_geometric.data import Data

    return Data(
        x=torch.as_tensor(features[snapshot.rows], dtype=torch.float32),
        edge_index=torch.as_tensor(snapshot.edges, dtype=torch.long),
        num_nodes=len(snapshot.rows),
    )
