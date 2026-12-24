"""Sparse Torch message passing for systems without the PyG wheel."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class TensorGraph:
    x: torch.Tensor
    edge_index: torch.Tensor

    @property
    def num_edges(self) -> int:
        return self.edge_index.shape[1]

    def to(self, device: torch.device) -> "TensorGraph":
        return TensorGraph(self.x.to(device), self.edge_index.to(device))

    def clone(self) -> "TensorGraph":
        return TensorGraph(self.x.clone(), self.edge_index.clone())


def _loops(x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    source, target = edge_index
    keep = source != target
    loops = torch.arange(len(x), device=x.device)
    return torch.cat((source[keep], loops)), torch.cat((target[keep], loops))


class GCN(nn.Module):
    def __init__(self, input_width: int, hidden: int):
        super().__init__()
        self.transform = nn.Linear(input_width, hidden, bias=False)
        self.bias = nn.Parameter(torch.zeros(hidden))

    def forward(self, x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        source, target = _loops(x, edges)
        norms = x.new_zeros(len(x)).index_add_(0, target, x.new_ones(len(target))).rsqrt()
        hidden = self.transform(x)
        weights = norms[source] * norms[target]
        return hidden.new_zeros(hidden.shape).index_add_(0, target, hidden[source] * weights[:, None]) + self.bias


class SAGE(nn.Module):
    def __init__(self, input_width: int, hidden: int):
        super().__init__()
        self.root = nn.Linear(input_width, hidden, bias=False)
        self.neighbor = nn.Linear(input_width, hidden)

    def forward(self, x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        source, target = edges
        count = x.new_zeros(len(x)).index_add_(0, target, x.new_ones(len(target)))
        aggregated = x.new_zeros(x.shape).index_add_(0, target, x[source])
        return self.root(x) + self.neighbor(aggregated / count.clamp(min=1)[:, None])


class GAT(nn.Module):
    def __init__(self, input_width: int, hidden: int):
        super().__init__()
        self.transform = nn.Linear(input_width, hidden, bias=False)
        self.source_weight = nn.Parameter(torch.empty(hidden))
        self.target_weight = nn.Parameter(torch.empty(hidden))
        self.bias = nn.Parameter(torch.zeros(hidden))
        nn.init.xavier_uniform_(self.source_weight.unsqueeze(0))
        nn.init.xavier_uniform_(self.target_weight.unsqueeze(0))

    def forward(self, x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        source, target = _loops(x, edges)
        hidden = self.transform(x)
        left = hidden @ self.source_weight
        right = hidden @ self.target_weight
        attention = F.leaky_relu(left[source] + right[target], 0.2)
        maximum = hidden.new_full((len(hidden),), -torch.inf)
        maximum.scatter_reduce_(0, target, attention.detach(), reduce="amax")
        numerator = (attention - maximum[target]).exp()
        denominator = hidden.new_zeros(len(hidden)).index_add_(0, target, numerator)
        weights = numerator / denominator[target]
        return hidden.new_zeros(hidden.shape).index_add_(0, target, hidden[source] * weights[:, None]) + self.bias
