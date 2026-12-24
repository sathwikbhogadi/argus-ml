"""Elliptic++ transaction and actor tables with lineage-aware overlap audit."""

import csv
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as arrow_csv

from argus.utils import digest, sha256

SOURCE = "https://github.com/git-disl/EllipticPlusPlus"

TRANSACTIONS = ("txs_features.csv", "txs_classes.csv", "txs_edgelist.csv")
ACTORS = ("wallets_features.csv", "wallets_classes.csv", "AddrAddr_edgelist.csv",
          "AddrTx_edgelist.csv", "TxAddr_edgelist.csv")


def _features(path: Path, id_column: str, id_type: pa.DataType) -> tuple[pa.Table, str]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        names = next(csv.reader(file), [])
    steps = [name for name in names if "".join(c for c in name.lower() if c.isalpha())
             in {"step", "timestep", "ts"}]
    if id_column not in names or len(set(names)) != len(names) or len(steps) != 1 or len(names) < 3:
        raise ValueError(f"{path.name}: expected identifier, time step and numeric feature columns")
    types = dict.fromkeys(names, pa.float32())
    types[id_column], types[steps[0]] = id_type, pa.int16()
    table = _read(path, types, required=(id_column, steps[0]))
    time = table[steps[0]].to_numpy()
    if np.any((time < 1) | (time > 49)):
        raise ValueError(f"{path.name}: invalid snapshot index")
    for name in names:
        if name not in {id_column, steps[0]} and np.isinf(table[name].to_numpy()).any():
            raise ValueError(f"{path.name}: nonfinite features")
    return table, steps[0]


def _read(path: Path, types: dict, *, required: tuple[str, ...] | None = None) -> pa.Table:
    table = arrow_csv.read_csv(path, read_options=arrow_csv.ReadOptions(use_threads=False),
                               convert_options=arrow_csv.ConvertOptions(
        column_types=types, strings_can_be_null=True))
    if list(table.column_names) != list(types) or not len(table) or any(table[key].null_count for key in (required or tuple(types))):
        raise ValueError(f"{path.name}: unexpected columns, empty table or nulls")
    return table


def _lookup(sorted_ids: np.ndarray, keys: np.ndarray, name: str) -> np.ndarray:
    rows = np.searchsorted(sorted_ids, keys)
    if np.any(rows >= len(sorted_ids)) or not np.array_equal(sorted_ids[rows], keys):
        raise ValueError(f"{name}: unknown relationship endpoint")
    return rows


def _labels(path: Path, key: str, kind: pa.DataType) -> tuple[np.ndarray, np.ndarray]:
    table = _read(path, {key: kind, "class": pa.string()})
    ids = table[key].to_numpy()
    order = np.argsort(ids, kind="stable")
    values = {"1": 1, "2": 0, "3": -1, "unknown": -1}
    raw = table["class"].to_pylist()
    if len(np.unique(ids)) != len(ids) or any(value not in values for value in raw):
        raise ValueError(f"{path.name}: invalid labels or duplicate identifiers")
    return ids[order], np.array([values[value] for value in raw], dtype=np.int8)[order]


def load(root: Path, *, elliptic_root: Path | None = None) -> tuple[dict, dict]:
    tx_root = root / "Transactions Dataset"
    wallet_root = root / "Actors Dataset"
    tx_root = tx_root if tx_root.is_dir() else root
    wallet_root = wallet_root if wallet_root.is_dir() else root
    files = {name: tx_root / name for name in TRANSACTIONS}
    files.update({name: wallet_root / name for name in ACTORS})
    hashes = {name: sha256(path) for name, path in files.items()}
    tx, tx_step = _features(files["txs_features.csv"], "txId", pa.int64())
    wallets, wallet_step = _features(files["wallets_features.csv"], "address", pa.string())
    tx_ids, tx_labels = _labels(files["txs_classes.csv"], "txId", pa.int64())
    wallet_ids, wallet_labels = _labels(files["wallets_classes.csv"], "address", pa.string())
    tx_rows = _lookup(tx_ids, tx["txId"].to_numpy(), "txs_features.csv")
    if len(tx_rows) != len(tx_ids) or len(np.unique(tx_rows)) != len(tx_ids):
        raise ValueError("Transaction features must cover the label inventory exactly once")
    wallet_rows = _lookup(wallet_ids, wallets["address"].to_numpy(), "wallets_features.csv")
    wallet_pairs = wallet_rows * 50 + wallets[wallet_step].to_numpy()
    pairs, multiplicity = np.unique(wallet_pairs, return_counts=True)
    repeated_pairs = pairs[multiplicity > 1]
    duplicate_rows = wallets.take(np.flatnonzero(np.isin(wallet_pairs, repeated_pairs)))
    if len(duplicate_rows):
        distinct_rows = duplicate_rows.group_by(duplicate_rows.column_names, use_threads=False).aggregate([])
        exact_repeats = len(duplicate_rows) - len(distinct_rows)
    else:
        exact_repeats = 0
    steps = np.empty(len(tx_ids), dtype=np.int16)
    steps[tx_rows] = tx[tx_step].to_numpy()
    relations = {}
    for filename, left, right, left_ids, right_ids, left_kind, right_kind in (
        ("txs_edgelist.csv", "txId1", "txId2", tx_ids, tx_ids, pa.int64(), pa.int64()),
        ("AddrAddr_edgelist.csv", "input_address", "output_address", wallet_ids, wallet_ids, pa.string(), pa.string()),
        ("AddrTx_edgelist.csv", "input_address", "txId", wallet_ids, tx_ids, pa.string(), pa.int64()),
        ("TxAddr_edgelist.csv", "txId", "output_address", tx_ids, wallet_ids, pa.int64(), pa.string()),
    ):
        table = _read(files[filename], {left: left_kind, right: right_kind})
        relations[filename] = np.stack((
            _lookup(left_ids, table[left].to_numpy(), filename),
            _lookup(right_ids, table[right].to_numpy(), filename),
        ))
    if any(sha256(files[name]) != value for name, value in hashes.items()):
        raise ValueError("Elliptic++ input changed while reading")
    parent_overlap = None
    if elliptic_root is not None:
        from argus.data.adapters.elliptic import load as load_elliptic

        parent = load_elliptic(elliptic_root)
        common, child_rows, parent_rows = np.intersect1d(tx_ids, parent.ids, return_indices=True)
        child_edge = relations["txs_edgelist.csv"]
        overlapping_child = np.isin(child_edge[0], child_rows) & np.isin(child_edge[1], child_rows)
        # Encode exact directed endpoint pairs by their row in the parent's sorted namespace.
        shared_pairs = _lookup(parent.ids, tx_ids[child_edge[:, overlapping_child]], "overlap")
        parent_codes = parent.edges[0] * len(parent.ids) + parent.edges[1]
        child_codes = shared_pairs[0] * len(parent.ids) + shared_pairs[1]
        parent_overlap = {
            "parent_fingerprint": parent.manifest["version"], "transaction_ids": int(len(common)),
            "exact_directed_edges": int(len(np.intersect1d(parent_codes, child_codes))),
            "label_disagreements_on_shared_ids": int(np.count_nonzero(tx_labels[child_rows] != parent.labels[parent_rows])),
            "snapshot_disagreements_on_shared_ids": int(np.count_nonzero(steps[child_rows] != parent.steps[parent_rows])),
        }
    manifest = {
        "dataset": "elliptic-plus", "source": SOURCE, "independent_of_elliptic": False,
        "unit": "transaction and wallet address", "transactions": len(tx_ids), "wallets": len(wallet_ids),
        "wallet_snapshot_rows": len(wallets),
        "address_snapshot_duplicate_keys": len(repeated_pairs),
        "address_snapshot_excess_rows": len(wallet_pairs) - len(pairs),
        "address_snapshot_exact_duplicate_rows": exact_repeats, "relations": {key: edges.shape[1] for key, edges in relations.items()},
        "parent_overlap": parent_overlap, "version": digest(hashes), "sha256": hashes,
        "feature_nulls": {name: {column: table[column].null_count for column in table.column_names
                                  if table[column].null_count}
                          for name, table in (("transactions", tx), ("wallet_snapshots", wallets))},
        "transaction_labels": {k: int((tx_labels == v).sum()) for k, v in
                               (("illicit", 1), ("licit", 0), ("unknown", -1))},
        "wallet_labels": {k: int((wallet_labels == v).sum()) for k, v in
                          (("illicit", 1), ("licit", 0), ("unknown", -1))},
        "observability": "Release aggregates and address labels require separate availability review.",
    }
    return {"transactions": tx, "wallet_features": wallets, "transaction_ids": tx_ids,
            "wallet_ids": wallet_ids, "transaction_labels": tx_labels, "wallet_labels": wallet_labels,
            "transaction_steps": steps, "wallet_feature_steps": wallets[wallet_step].to_numpy(),
            "wallet_feature_rows": wallet_rows, "relationships": relations}, manifest
