"""Validate the unmodified, headerless-feature Elliptic CSV release."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq

from argus.utils import digest, json_write, sha256

FILES = ("elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv")
REPORTED_ROWS = (203_769, 234_355)
FEATURES = ["step", *[f"local_{index:03d}" for index in range(1, 94)],
            *[f"aggregate_{index:03d}" for index in range(1, 73)]]
SOURCE = "https://www.kaggle.com/datasets/ellipticco/elliptic-data-set"


def _read(path: Path, schema: pa.Schema, *, headerless: bool = False) -> pa.Table:
    table = csv.read_csv(
        path,
        read_options=csv.ReadOptions(
            column_names=schema.names if headerless else None, use_threads=False
        ),
        parse_options=csv.ParseOptions(ignore_empty_lines=False),
        convert_options=csv.ConvertOptions(column_types=schema),
    )
    if table.schema != schema:
        raise ValueError(f"{path.name}: expected columns {schema.names}")
    if any(column.null_count for column in table.columns):
        raise ValueError(f"{path.name}: missing values")
    return table


def _id_index(sorted_ids: np.ndarray, keys: np.ndarray, file: str) -> np.ndarray:
    positions = np.searchsorted(sorted_ids, keys)
    if np.any(positions == len(sorted_ids)) or np.any(sorted_ids[positions] != keys):
        raise ValueError(f"{file}: unresolved transaction identifier")
    return positions


@dataclass(frozen=True)
class Elliptic:
    ids: np.ndarray
    steps: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    edges: np.ndarray
    manifest: dict[str, Any]

    def masks(self, protocol: str) -> dict[str, np.ndarray]:
        if protocol not in {"prospective", "benchmark"}:
            raise ValueError(f"Unsupported Elliptic protocol {protocol!r}")
        known = self.labels >= 0
        cutoff = 30 if protocol == "prospective" else 34
        return {
            "train": known & (self.steps <= cutoff),
            "validation": known & (self.steps > cutoff) & (self.steps <= 34),
            "test": known & (self.steps > 34),
        }

    def inputs(self, protocol: str, feature_view: str = "default") -> tuple[np.ndarray, list[str]]:
        if feature_view == "snapshot_degree" and protocol == "prospective":
            # The validated release has no edges between different snapshots.
            outgoing, incoming = (np.bincount(rows, minlength=len(self.ids)) for rows in self.edges)
            features = np.column_stack((self.features[:, 0], np.log1p(incoming), np.log1p(outgoing)))
            return features.astype(np.float32), ["step", "log_in_degree", "log_out_degree"]
        if feature_view != "default":
            raise ValueError(f"Unsupported feature view {feature_view!r} for {protocol!r}")
        if protocol == "prospective":
            return self.features[:, :1], FEATURES[:1]
        if protocol == "benchmark":
            return self.features, FEATURES
        raise ValueError(f"Unsupported Elliptic protocol {protocol!r}")


def load(
    root: Path, *, fixture: bool = False, provider_version: str | None = None
) -> Elliptic:
    paths = [root / file for file in FILES]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Elliptic CSVs in {root}: {', '.join(missing)}")
    if (root / "ARGUS_SYNTHETIC_FIXTURE").is_file() != fixture:
        raise ValueError("Fixture marker and fixture setting disagree")
    hashes = {path.name: sha256(path) for path in paths}
    expected = pa.schema([("txId", pa.int64()), ("step", pa.int16()),
                          *[(name, pa.float32()) for name in FEATURES[1:]]])
    raw = _read(paths[0], expected, headerless=True)
    classes = _read(paths[1], pa.schema([("txId", pa.int64()), ("class", pa.string())]))
    edge = _read(paths[2], pa.schema([("txId1", pa.int64()), ("txId2", pa.int64())]))
    if not len(raw) or not len(classes) or not len(edge):
        raise ValueError("All three CSVs must contain data rows")
    raw_ids = raw["txId"].to_numpy()
    order = np.argsort(raw_ids, kind="stable")
    ids = raw_ids[order]
    if np.any(ids < 0) or np.any(ids[1:] == ids[:-1]):
        raise ValueError("Invalid or duplicate transaction ID")
    steps = raw["step"].to_numpy()[order]
    if np.any((steps < 1) | (steps > 49)):
        raise ValueError("Snapshot index must be between 1 and 49")
    if not fixture and (
        (len(ids), len(edge)) != REPORTED_ROWS or not np.array_equal(np.unique(steps), np.arange(1, 50))
    ):
        raise ValueError("Row counts or snapshot coverage differ from the published release")
    x = np.empty((len(ids), len(FEATURES)), dtype=np.float32)
    for index, name in enumerate(FEATURES):
        x[:, index] = raw[name].to_numpy()[order]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite feature values")
    by_id = _id_index(ids, classes["txId"].to_numpy(), paths[1].name)
    if len(by_id) != len(ids) or len(np.unique(by_id)) != len(ids):
        raise ValueError("Class file must cover every transaction exactly once")
    classes_map = {"unknown": -1, "1": 1, "2": 0}
    try:
        labels = np.empty(len(ids), dtype=np.int8)
        labels[by_id] = [classes_map[label] for label in classes["class"].to_pylist()]
    except KeyError as error:
        raise ValueError(f"Unexpected Elliptic label {error.args[0]!r}") from error
    edges = np.stack([
        _id_index(ids, edge[key].to_numpy(), paths[2].name) for key in ("txId1", "txId2")
    ])
    if np.any(steps[edges[0]] != steps[edges[1]]):
        raise ValueError("Elliptic edge crosses a snapshot boundary")
    if np.any(edges[0] == edges[1]):
        raise ValueError("Unexpected Elliptic payment self-loop")
    ids_per_edge = edges[0] * len(ids) + edges[1]
    if len(np.unique(ids_per_edge)) != len(ids_per_edge):
        raise ValueError("Duplicate directed edge")
    if any(sha256(path) != hashes[path.name] for path in paths):
        raise ValueError("Raw input changed during validation")
    manifest = {
        "dataset": "elliptic", "fixture": fixture, "source": None if fixture else SOURCE,
        "provider_version": provider_version, "version": digest(hashes),
        "sha256": hashes, "nodes": len(ids), "edges": edges.shape[1], "feature_count": x.shape[1],
        "snapshot_counts": [
            {"step": int(step), **{
                name: int(np.count_nonzero((steps == step) & (labels == code)))
                for name, code in classes_map.items()
            }} for step in np.unique(steps)
        ],
    }
    return Elliptic(ids, steps, x, labels, edges, manifest)


def write_processed(dataset: Elliptic, output: Path, protocol: str) -> None:
    inputs, names = dataset.inputs(protocol)
    output.mkdir(parents=True, exist_ok=False)
    nodes = {"tx_id": dataset.ids, "step": dataset.steps, "label": dataset.labels}
    nodes.update({name: inputs[:, index] for index, name in enumerate(names) if name != "step"})
    pq.write_table(pa.table(nodes), output / "nodes.parquet")
    pq.write_table(pa.table({"source": dataset.edges[0], "target": dataset.edges[1]}),
                   output / "edges.parquet")
    json_write(output / "data_manifest.json", {
        **dataset.manifest, "protocol": protocol, "input_columns": names,
        "mapping": "Zero-based row ordinal of nodes.parquet, sorted by tx_id",
    })
