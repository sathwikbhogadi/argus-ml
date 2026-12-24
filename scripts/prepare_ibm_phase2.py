"""Materialize the complete IBM HI-Small chronological benchmark."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from argus.data.adapters import ibm_aml
from argus.independent import chronological_splits

FEATURES = ("log_received", "log_paid", "log_prior_outgoing",
            "log_prior_incoming", "minute_of_day_fraction")


def prepare(source: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    table, manifest = ibm_aml.load(source)
    print(f"Parsed {len(table):,} transactions", flush=True)
    row_hash = np.empty(len(table), dtype=np.uint64)
    offset = 0
    for batch in table.to_batches(max_chunksize=65_536):
        size = len(batch)
        row_hash[offset:offset + size] = pd.util.hash_pandas_object(
            batch.to_pandas(), index=False).to_numpy()
        offset += size
    ordered = np.sort(row_hash)
    possible_duplicates = np.r_[False, ordered[1:] == ordered[:-1]]
    candidate_hashes = np.unique(ordered[possible_duplicates])
    candidate_rows = table.take(np.flatnonzero(np.isin(row_hash, candidate_hashes)))
    duplicates = len(candidate_rows) - len(candidate_rows.group_by(table.column_names).aggregate([]))
    manifest["exact_duplicate_rows_beyond_first"] = duplicates
    manifest["null_counts"] = dict(zip(table.column_names, (c.null_count for c in table.columns)))
    print(f"Validated duplicates ({duplicates:,} beyond first); constructing causal account graph",
          flush=True)
    x, y, times = ibm_aml.arrays(table)
    endpoints, accounts = ibm_aml.account_endpoints(table)
    manifest["accounts"] = accounts
    manifest["transaction_edges"] = len(table)
    manifest["self_loop_transactions"] = int(np.count_nonzero(endpoints[0] == endpoints[1]))
    manifest["raw_timestamp_regressions"] = int(np.count_nonzero(times[1:] < times[:-1]))
    manifest["feature_names"] = FEATURES
    manifest["split_protocol"] = "Chronological 60/20/20, whole equal-minute groups, no label balancing."
    manifest["partitions"] = {}
    chronological = chronological_splits(times)
    for name, rows in chronological.items():
        positives = int(y[rows].sum())
        if not 0 < positives < len(rows):
            raise ValueError(f"{name} requires both label classes")
        manifest["partitions"][name] = {
            "rows": len(rows), "positives": positives, "prevalence": positives / len(rows),
            "start_epoch": int(times[rows].min()), "end_epoch": int(times[rows].max()),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        pending = Path(staging)/"complete"
        pending.mkdir()
        for key, values in {"features": x, "labels": y, "times": times, "endpoints": endpoints,
                            **chronological}.items():
            np.save(pending/f"{key}.npy", values, allow_pickle=False)
        (pending/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        pending.rename(output)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
