"""Persistent, gated registry for numeric IBM AML replay models."""
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.special import expit


class Registry:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS versions (
                    id TEXT PRIMARY KEY, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS state (
                    slot INTEGER PRIMARY KEY CHECK(slot = 1), active TEXT NOT NULL,
                    prior TEXT, FOREIGN KEY(active) REFERENCES versions(id),
                    FOREIGN KEY(prior) REFERENCES versions(id)
                );
                CREATE TABLE IF NOT EXISTS changes (
                    sequence INTEGER PRIMARY KEY, action TEXT NOT NULL,
                    incumbent TEXT, candidate TEXT NOT NULL, evidence TEXT NOT NULL
                );
            """)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @staticmethod
    def add(db, payload):
        text = json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False)
        version = hashlib.sha256(text.encode()).hexdigest()
        db.execute("INSERT OR IGNORE INTO versions VALUES (?, ?)", (version, text))
        return version

    @staticmethod
    def audit(db, action, incumbent, candidate, evidence):
        db.execute("INSERT INTO changes(action, incumbent, candidate, evidence) VALUES (?, ?, ?, ?)",
                   (action, incumbent, candidate, json.dumps(evidence, allow_nan=False)))

    def initialize(self, payload):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            version = self.add(db, payload)
            db.execute("INSERT INTO state VALUES (1, ?, NULL)", (version,))
            self.audit(db, "initialize", None, version, {})
        return version

    def active(self):
        with closing(self.connect()) as db:
            version, state = db.execute("""
              SELECT v.id, v.payload FROM state s JOIN versions v ON s.active = v.id WHERE s.slot = 1
            """).fetchone()
        if hashlib.sha256(state.encode()).hexdigest() != version:
            raise ValueError("Registry artifact checksum mismatch")
        return version, json.loads(state)

    def promote(self, expected, payload, *, recent_before, recent_candidate,
                historical_before, historical_candidate, historical_floor):
        evidence = {"recent_before": recent_before, "recent_candidate": recent_candidate,
                    "historical_before": historical_before, "historical_candidate": historical_candidate,
                    "historical_floor": historical_floor}
        if not all(np.isfinite(value) and 0 <= value <= 1 for value in evidence.values()):
            raise ValueError("Invalid promotion metrics")
        accepted = recent_candidate > recent_before and historical_candidate >= max(
            historical_floor, historical_before)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            incumbent, = db.execute("SELECT active FROM state WHERE slot = 1").fetchone()
            if incumbent != expected:
                raise RuntimeError("The active model changed before promotion")
            candidate = self.add(db, payload)
            if accepted and candidate != incumbent:
                db.execute("UPDATE state SET active = ?, prior = ? WHERE slot = 1",
                           (candidate, incumbent))
                self.audit(db, "promote", incumbent, candidate, evidence)
            else:
                self.audit(db, "reject", incumbent, candidate, evidence)
        return bool(accepted and candidate != incumbent)

    def rollback(self, expected):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            active, prior = db.execute("SELECT active, prior FROM state WHERE slot = 1").fetchone()
            if active != expected or prior is None:
                raise RuntimeError("Rollback requires the current model and a previous version")
            db.execute("UPDATE state SET active = ?, prior = NULL WHERE slot = 1", (prior,))
            self.audit(db, "rollback", active, prior, {})
        return prior


def probabilities(payload, observations):
    scaled = (observations.astype(np.float32) - np.asarray(payload["mean"], dtype=np.float32))
    scaled /= np.asarray(payload["scale"], dtype=np.float32)
    return expit(scaled @ np.asarray(payload["coef"], dtype=np.float32) + payload["intercept"])
