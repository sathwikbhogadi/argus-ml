"""Validate the full Elliptic++ release and produce temporal wallet benchmark arrays."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from argus.data.adapters import elliptic_plus
from argus.elliptic_plus_graph import RELATIONS, edge_steps, features, snapshot
from argus.utils import sha256


def build(raw, target):
    if target.exists():
        raise FileExistsError(target)
    data, manifest = elliptic_plus.load(raw, elliptic_root=Path("datasets/raw/elliptic"))
    combined, combined_time = elliptic_plus._features(
        raw/"wallets_features_classes_combined.csv", "address", pa.string())
    wallets = data["wallet_features"]
    released_class = combined["class"].to_numpy()
    expected = data["wallet_labels"][data["wallet_feature_rows"]]
    canonical = np.select((expected == 1, expected == 0), (1, 2), default=3)
    if not combined.drop(["class"]).equals(wallets) or not np.array_equal(released_class, canonical):
        raise ValueError("Combined wallet feature/class table disagrees with source tables")
    del combined, wallets
    manifest["combined_feature_labels_sha256"] = sha256(raw/"wallets_features_classes_combined.csv")
    manifest["combined_snapshot_step_column"] = combined_time
    for field in ("transactions", "wallet_features"):
        table = data.pop(field)
        manifest[field + "_columns"] = table.column_names
        del table
    manifest["relation_validation"] = {}
    for name, edges in data["relationships"].items():
        times = edge_steps(name, edges, data["transaction_steps"])
        right_count = len(data[RELATIONS[name][2] + "_ids"])
        pair = edges[0] * right_count + edges[1]
        manifest["relation_validation"][name] = {"duplicates": int(len(pair) - len(np.unique(pair))),
            "first_step": int(times.min()) if times is not None else None,
            "last_step": int(times.max()) if times is not None else None}
    cutoff, local, history, tx_context, samples = features(data)
    y = data["wallet_labels"]
    manifest["wallet_protocol"] = {
        "scoring": "End of snapshot after first observed transaction incidence; one prediction per eligible wallet.",
        "features": "Only timing and directed transaction-incidence structure observed by cutoff. Lifetime-only wallet relation excluded.",
        "labels": "Published wallet labels. Arrival timestamps unavailable.",
        "train": [1,30], "validation": [31,34], "test": [35,49],
    }
    mask = cutoff <= 49
    manifest["wallets_without_incidence_before_49"] = int((~mask).sum())
    splits = {}
    for name, lo, hi in (("train",1,30), ("validation",31,34), ("test",35,49)):
        all_rows = np.flatnonzero((cutoff >= lo) & (cutoff <= hi))
        rows = all_rows[y[all_rows] >= 0]
        count = int(y[rows].sum())
        if not 0 < count < len(rows):
            raise ValueError(f"Coverage check failed in {name}")
        splits[name] = rows
        if name == "test":
            splits["investigation"] = all_rows
        manifest["wallet_protocol"][name + "_counts"] = {"known": len(rows), "illicit": count,
                                                           "unknown": len(all_rows) - len(rows)}
    print(json.dumps(manifest["wallet_protocol"]), flush=True)
    example = snapshot(data, 1)
    assert example.validate(raise_on_error=True)
    manifest["pyg_snapshot_1"] = {"nodes": {name: int(example[name].num_nodes) for name in example.node_types},
                                  "edges": {"/".join(edge): int(example[edge].num_edges) for edge in example.edge_types}}
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp)/"complete"
        staged.mkdir()
        for name, array in {"labels": y, "cutoff": cutoff, "local": local, "history": history,
                            "tx_context": tx_context, "samples": samples,
                            "tx_ids": data["transaction_ids"], "tx_steps": data["transaction_steps"], **splits}.items():
            np.save(staged/(name+".npy"), array, allow_pickle=False)
        pq.write_table(pa.table({"address": pa.array(data["wallet_ids"])}), staged/"wallet_ids.parquet",
                       compression="zstd")
        for name, edges in data["relationships"].items():
            np.save(staged/(name.removesuffix(".csv")+".npy"), edges.astype(np.int32), allow_pickle=False)
        (staged/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staged.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("datasets/raw/elliptic-plus"))
    p.add_argument("--target", type=Path, default=Path("datasets/processed/elliptic-plus-observed"))
    args = p.parse_args()
    build(args.raw, args.target)
