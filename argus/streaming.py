"""Idempotent local snapshot replay with durable label and prediction history."""

from contextlib import closing
from pathlib import Path
import sqlite3
from time import sleep

import numpy as np
from scipy.stats import ks_2samp

from argus.inference import Run
from argus.utils import now


def replay(run: Run, path: Path, *, delay: int = 2, rate: float = 0) -> dict:
    if not 1 <= delay <= 10 or not np.isfinite(rate) or rate < 0:
        raise ValueError("delay must be 1–10 snapshots and rate must be nonnegative")
    path.parent.mkdir(parents=True, exist_ok=True)
    first = 31 if run.config.protocol == "prospective" else 35
    past = [score for _, step, score in run.recorded if step < first]
    with closing(sqlite3.connect(path, timeout=10)) as database:
        with database:
            database.executescript(
                """CREATE TABLE IF NOT EXISTS stream (
                       model TEXT PRIMARY KEY, delay INTEGER NOT NULL, checkpoint INTEGER NOT NULL
                   );
                   CREATE TABLE IF NOT EXISTS predictions (
                       model TEXT NOT NULL, tx_id TEXT NOT NULL, step INTEGER NOT NULL,
                       score REAL NOT NULL, alert INTEGER NOT NULL, predicted_at TEXT NOT NULL,
                       PRIMARY KEY (model, tx_id)
                   );
                   CREATE TABLE IF NOT EXISTS delayed_labels (
                       model TEXT NOT NULL, tx_id TEXT NOT NULL, label INTEGER NOT NULL,
                       available_step INTEGER NOT NULL,
                       PRIMARY KEY (model, tx_id)
                   );
                   CREATE TABLE IF NOT EXISTS drift (
                       model TEXT NOT NULL, step INTEGER NOT NULL, prediction_ks REAL,
                       PRIMARY KEY (model, step)
                   );"""
            )
            database.execute("INSERT OR IGNORE INTO stream VALUES (?, ?, ?)", (run.version, delay, first - 1))
        configured_delay, checkpoint = database.execute(
            "SELECT delay, checkpoint FROM stream WHERE model = ?", (run.version,)
        ).fetchone()
        if configured_delay != delay:
            raise ValueError("Existing stream checkpoint uses a different label delay")
        for step, snapshot in run.snapshot_index.items():
            if step <= checkpoint:
                continue
            if rate:
                sleep(1.0 / rate)
            identifiers = [int(tx) for tx in run.data.ids[snapshot.rows]]
            predictions = run.predict(identifiers)
            scores = [prediction["risk_score"] for prediction in predictions]
            drift = float(ks_2samp(past, scores, method="asymp").statistic) if past else None
            with database:
                database.execute("BEGIN IMMEDIATE")
                current = database.execute(
                    "SELECT checkpoint FROM stream WHERE model = ?", (run.version,)
                ).fetchone()[0]
                if current >= step:
                    continue
                database.executemany(
                    "INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)",
                    [(run.version, p["transaction_id"], step, p["risk_score"],
                      int(p["risk_score"] >= run.threshold), p["predicted_at"]) for p in predictions],
                )
                # Reveal the eligible labels in the same transaction as this snapshot's predictions.
                # The first replayed labeled snapshot is the start of the reveal stream.
                available = min(step - delay, run.cutoff)
                if available >= first:
                    revealed = np.flatnonzero((run.data.steps == available) & (run.data.labels >= 0))
                    database.executemany(
                        "INSERT OR IGNORE INTO delayed_labels VALUES (?, ?, ?, ?)",
                        [(run.version, str(run.data.ids[row]), int(run.data.labels[row]), step)
                         for row in revealed],
                    )
                database.execute("INSERT INTO drift VALUES (?, ?, ?)", (run.version, step, drift))
                database.execute("UPDATE stream SET checkpoint = ? WHERE model = ?", (step, run.version))
        cutoff = database.execute(
            "SELECT checkpoint FROM stream WHERE model = ?", (run.version,)
        ).fetchone()[0]
        count, alerts = database.execute(
            "SELECT count(*), coalesce(sum(alert),0) FROM predictions WHERE model = ?", (run.version,)
        ).fetchone()
        revealed = database.execute(
            "SELECT count(*) FROM delayed_labels WHERE model = ?", (run.version,)
        ).fetchone()[0]
        return {"model": run.version, "fixture": run.config.fixture, "checkpoint": cutoff,
                "predictions": count, "alerts": alerts, "revealed_labels": revealed,
                "delay_snapshots": delay, "type": "local historical snapshot replay", "reported_at": now()}
