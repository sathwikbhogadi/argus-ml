"""Memory-mapped views of the two exact publisher T-graph binary releases.

Layout entries are release-specific DGL NDArray offsets. This reader accepts
only the identified binaries, validates array headers, and never invokes
pickle or the generic DGL deserializer.
"""

import struct
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from argus.utils import sha256

SOURCE = "https://github.com/squareRoot3/Rethinking-Anomaly-Detection"
ARRAY_MAGIC = 0xDD5E40F096B4A13F
RELEASES = {
    "tfinance": {
        "size": 682904644,
        "sha256": "b7d853ec4079e9f7137c03f78a044b1c33d0ff5ed6caa297b895542a7c8e3700",
        "nodes": 39357, "edges": 42445086, "row_format": "coo",
        "rows": 4594, "neighbors": 339565330, "labels": 679126161, "features": 679755944,
    },
    "tsocial": {
        "size": 4110300257,
        "sha256": "8d577114cff12f7de35eda2974f17825ef9febe20c661e95e8d21072a6dfc8d0",
        "nodes": 5781065, "edges": 146211016, "row_format": "csr",
        "rows": 4594, "neighbors": 46253170, "labels": 2848114839, "features": 2385629570,
    },
}


@dataclass
class StaticGraph:
    features: np.ndarray
    labels: np.ndarray
    starts: np.ndarray
    neighbors: np.ndarray


def tensor(path: Path, offset: int, shape: tuple[int, ...], dtype: str) -> np.memmap:
    with path.open("rb") as data:
        data.seek(offset)
        header = data.read(40 + 8 * len(shape))
    magic, reserved, device, device_id, ndim, code, bits, lanes = struct.unpack(
        "<QQiiiBBH", header[:32])
    stored_shape = struct.unpack(f"<{len(shape)}Q", header[32:-8])
    size, = struct.unpack("<Q", header[-8:])
    expected_code = 2 if dtype == "<f8" else 0
    if ((magic, reserved, device, device_id, ndim, code, bits, lanes)
            != (ARRAY_MAGIC, 0, 1, 0, len(shape), expected_code, 64, 1)
            or stored_shape != shape or size != int(np.prod(shape)) * 8
            or offset + len(header) + size > path.stat().st_size):
        raise ValueError("Unexpected tensor header in publisher graph")
    return np.memmap(path, dtype=dtype, mode="r", offset=offset + len(header), shape=shape)


def load(path: Path, dataset: str) -> tuple[StaticGraph, dict]:
    spec = RELEASES[dataset]
    if path.stat().st_size != spec["size"] or sha256(path) != spec["sha256"]:
        raise ValueError("Unsupported publisher graph or changed input bytes")
    nodes, edges = spec["nodes"], spec["edges"]
    neighbors = tensor(path, spec["neighbors"], (edges,), "<i8")
    if neighbors.min() < 0 or neighbors.max() >= nodes:
        raise ValueError("Graph edge endpoint out of bounds")
    if spec["row_format"] == "coo":
        rows = tensor(path, spec["rows"], (edges,), "<i8")
        previous = -1
        for start in range(0, edges, 1_000_000):
            block = rows[start:start + 1_000_000]
            if block[0] < previous or np.any(block[1:] < block[:-1]):
                raise ValueError("Expected publisher COO grouped by source")
            previous = int(block[-1])
        if rows[0] < 0 or rows[-1] >= nodes:
            raise ValueError("Graph source out of bounds")
        starts = np.searchsorted(rows, np.arange(nodes + 1))
    else:
        starts = tensor(path, spec["rows"], (nodes + 1,), "<i8")
        if starts[0] != 0 or starts[-1] != edges or np.any(starts[1:] < starts[:-1]):
            raise ValueError("Invalid publisher CSR row offsets")
    if dataset == "tfinance":
        raw_labels = tensor(path, spec["labels"], (nodes, 2), "<i8")
        if not np.isin(raw_labels, (0, 1)).all() or not (raw_labels.sum(axis=1) == 1).all():
            raise ValueError("Expected one-hot T-Finance labels")
        labels = raw_labels[:, 1].astype(np.int8)
        features = tensor(path, spec["features"], (nodes, 10), "<f8")
    else:
        raw_labels = tensor(path, spec["labels"], (nodes,), "<i8")
        if not np.isin(raw_labels, (0, 1)).all():
            raise ValueError("Expected binary T-Social labels")
        labels = raw_labels.astype(np.int8)
        features = tensor(path, spec["features"], (nodes, 10), "<i8")
    for start in range(0, nodes, 100_000):
        if not np.isfinite(features[start:start + 100_000]).all():
            raise ValueError("Missing or nonfinite node features")
    degree = np.diff(starts)
    manifest = {
        "dataset": dataset, "source": SOURCE, "sha256": spec["sha256"], "node_features": 10,
        "task": "static supervised anomaly node classification", "nodes": nodes,
        "release_directed_edge_entries": edges, "positive": "publisher anomaly class (1)",
        "negative": "publisher normal class (0)", "positives": int(labels.sum()),
        "timestamp_semantics": "none", "publisher_split_masks": False,
        "nonfinite_features": 0, "missing_labels": 0, "zero_outdegree": int((degree == 0).sum()),
        "degree_mean": float(degree.mean()), "degree_max": int(degree.max()),
    }
    if dataset == "tfinance":
        self_loops = 0
        repeated = 0
        for node, (start, stop) in enumerate(pairwise(starts)):
            adjacent = neighbors[start:stop]
            self_loops += int((adjacent == node).sum())
            repeated += len(adjacent) - len(np.unique(adjacent))
        manifest.update(self_loop_entries=self_loops, repeated_directed_entries=repeated)
    return StaticGraph(features, labels, starts, neighbors), manifest


def sample(graph: StaticGraph, seeds: np.ndarray, fanout: int,
           rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw fixed-budget directed edge entries, with replacement, for each seed."""
    if fanout <= 0 or np.any(seeds < 0) or np.any(seeds >= len(graph.labels)):
        raise ValueError("Invalid seed nodes or sampling fanout")
    begin, end = graph.starts[seeds], graph.starts[seeds + 1]
    valid = end > begin
    positions = begin[valid, None] + rng.integers(0, (end - begin)[valid, None],
                                                   size=(int(valid.sum()), fanout))
    return graph.neighbors[positions].ravel(), np.repeat(np.flatnonzero(valid), fanout)
