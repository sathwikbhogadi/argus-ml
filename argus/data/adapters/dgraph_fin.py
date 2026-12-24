"""DGraph-Fin publisher NPZ and official disjoint node splits."""

from pathlib import Path

import numpy as np

from argus.utils import digest, sha256

SOURCE = "https://github.com/DGraphXinye/DGraphFin_baseline"
MASK_KEYS = {"train": "train_mask", "validation": "valid_mask", "test": "test_mask"}


def _vector(values: np.ndarray, name: str) -> np.ndarray:
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{name} must be an integer vector")
    return values


def load(path: Path) -> tuple[dict, dict]:
    from zipfile import ZipFile

    limit = 800 * 1024**2
    with ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > 16 or sum(entry.file_size for entry in entries) > limit:
            raise ValueError("DGraph-Fin NPZ exceeds the supported archive bound")
    checksum = sha256(path)
    with np.load(path, allow_pickle=False) as source:
        required = {"x", "y", "edge_index", "edge_type", "edge_timestamp", *MASK_KEYS.values()}
        if not required.issubset(source.files):
            raise ValueError("DGraph-Fin NPZ is missing required publisher arrays")
        x, y, edges = source["x"], _vector(source["y"], "y"), source["edge_index"]
        kind = _vector(source["edge_type"], "edge_type")
        timestamps = _vector(source["edge_timestamp"], "edge_timestamp")
        masks = {name: _vector(source[key], key) for name, key in MASK_KEYS.items()}
    if x.ndim != 2 or x.shape != (len(y), 17) or not len(y) or x.dtype.kind not in "fiu":
        raise ValueError("DGraph-Fin requires a 17-column numeric node feature matrix")
    if not np.isfinite(x).all() or not np.isin(y, (0, 1, 2, 3)).all():
        raise ValueError("DGraph-Fin has invalid features or labels")
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError("DGraph-Fin expects an E-by-2 integer edge array")
    if len(edges) != len(kind) or len(edges) != len(timestamps) or edges.size == 0:
        raise ValueError("DGraph-Fin edge attribute lengths differ")
    if edges.min() < 0 or edges.max() >= len(y) or timestamps.min() < 0 or kind.min() < 0:
        raise ValueError("DGraph-Fin edge values are outside supported ranges")
    used = np.zeros(len(y), dtype=bool)
    counts = {}
    for label, indices in masks.items():
        if not len(indices) or indices.min() < 0 or indices.max() >= len(y):
            raise ValueError(f"Invalid DGraph-Fin {label} identifiers")
        if np.any(used[indices]) or len(np.unique(indices)) != len(indices):
            raise ValueError("DGraph-Fin splits overlap or contain duplicate indices")
        if np.any(y[indices] > 1):
            raise ValueError("DGraph-Fin evaluation splits must exclude background labels 2/3")
        used[indices] = True
        counts[label] = {"nodes": len(indices), "positives": int(y[indices].sum())}
    if sha256(path) != checksum:
        raise ValueError("DGraph-Fin input changed while reading")
    manifest = {
        "dataset": "dgraph-fin", "source": SOURCE, "synthetic": False,
        "unit": "Finvolution user", "positive": "publisher fraud label 1",
        "negative": "publisher normal label 0", "background": [2, 3],
        "split": "official nonchronological transductive split",
        "nodes": len(y), "edges": len(edges), "partitions": counts, "sha256": checksum,
        "version": digest({path.name: checksum}),
    }
    return {"x": x, "y": y, "edges": edges, "edge_type": kind, "edge_timestamp": timestamps,
            "splits": masks}, manifest
