"""Export recorded Elliptic++ wallet predictions to a read-only investigation index."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from argus.elliptic_plus_graph import processed

MODELS = ("logistic", "forest", "relation-sage", "temporal-sage")


def export(data, runs, output):
    if output.exists():
        raise FileExistsError(output)
    staging = output.with_suffix(".pending")
    if staging.exists():
        raise FileExistsError(staging)
    manifest = json.loads((data/"manifest.json").read_text(encoding="utf-8"))
    rows = processed(data, "investigation")
    addresses = pq.read_table(data/"wallet_ids.parquet").column("address").take(rows).to_pylist()
    cutoffs = processed(data, "cutoff")
    samples = processed(data, "samples")
    txid = processed(data, "tx_ids")
    txstep = processed(data, "tx_steps")
    with closing(sqlite3.connect(staging)) as db, db:
        db.executescript("""
            CREATE TABLE wallets (address TEXT PRIMARY KEY, wallet_row INTEGER UNIQUE, snapshot INTEGER,
                                  evidence TEXT NOT NULL);
            CREATE TABLE models (id TEXT PRIMARY KEY, kind TEXT NOT NULL, calibrated INTEGER NOT NULL,
                                  fingerprint TEXT NOT NULL, ap REAL NOT NULL);
            CREATE TABLE predictions (model TEXT NOT NULL, wallet_row INTEGER NOT NULL, risk REAL NOT NULL,
                                      entropy REAL NOT NULL, review INTEGER NOT NULL,
                                      PRIMARY KEY(model, wallet_row));
        """)
        def entries():
            for row, address in zip(rows, addresses):
                sample = samples[row]
                evidence = [{"transaction_id": str(txid[index]), "snapshot": int(txstep[index]),
                             "relation": role}
                            for role, role_sample in zip(("spends in", "credited by"), sample)
                            for index in role_sample if index < len(txid)]
                yield address, int(row), int(cutoffs[row]), json.dumps(evidence, separators=(",", ":"))
        db.executemany("INSERT INTO wallets VALUES (?, ?, ?, ?)", entries())
        for name in MODELS:
            identifier = name + "-17"
            directory = runs/identifier
            metrics = json.loads((directory/"metrics.json").read_text(encoding="utf-8"))
            db.execute("INSERT INTO models VALUES (?, ?, ?, ?, ?)", (identifier, name,
                       metrics["calibrated"], manifest["version"], metrics["metrics"]["ap"]))
            result = pq.read_table(directory/"investigation.parquet")
            if not np.array_equal(result["wallet_row"].to_numpy(), rows):
                raise ValueError("Investigation rows differ across trained artifacts")
            db.executemany("INSERT INTO predictions VALUES (?, ?, ?, ?, ?)",
                           ((identifier, int(row), float(risk), float(entropy), bool(review))
                            for row, risk, entropy, review in zip(*[result[k].to_numpy()
                                for k in ("wallet_row", "risk", "entropy", "review")])))
    staging.rename(output)
    print(f"{len(rows):,} wallet observations exported across {len(MODELS)} trained models", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/processed/elliptic-plus-observed"))
    parser.add_argument("--runs", type=Path, default=Path("results/elliptic-plus-observed"))
    args = parser.parse_args()
    export(args.data, args.runs, args.runs/"investigation.sqlite")
