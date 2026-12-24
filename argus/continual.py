"""Prequential delayed-label experiments for logistic adaptation policies."""

from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, brier_score_loss

from argus.config import Experiment
from argus.data.adapters.elliptic import load
from argus.evaluation import evaluate, threshold_from_validation
from argus.graph import snapshots
from argus.holdout import require_open_holdout
from argus.models.baselines import fit
from argus.utils import json_write


POLICIES = ("frozen", "periodic", "periodic_history", "drift", "replay")


def _shift(reference, current) -> float:
    return float(ks_2samp(reference, current, method="asymp").statistic)


def _quality(model, x, y, mask) -> dict:
    score = model.score(x[mask])
    return {"ap": float(average_precision_score(y[mask], score)),
            "brier": float(brier_score_loss(y[mask], score))}


def adapt(config: Experiment, *, delay: int = 2, periodicity: int = 3,
          drift_threshold: float = 0.6, development: bool = False) -> Path:
    if config.protocol != "prospective" or config.model != "logistic":
        raise ValueError("Adaptation currently requires prospective logistic regression")
    if not 1 <= delay <= 10 or periodicity < 1 or not 0 < drift_threshold <= 1:
        raise ValueError("Invalid delay, periodicity, or drift threshold")
    data = load(Path(config.raw), fixture=config.fixture, provider_version=config.provider_version)
    if not development:
        require_open_holdout(data.manifest)
    train_end, gate_end, final_window = (18, 20, 34) if development else (30, 34, 49)
    x, _ = data.inputs(config.protocol, config.feature_view)
    original = data.steps <= train_end
    historical = (data.steps > train_end) & (data.steps <= gate_end) & (data.labels >= 0)
    labeled_original = original & (data.labels >= 0)
    if any(np.unique(data.labels[rows]).size != 2 for rows in (historical, labeled_original)):
        raise ValueError("Historical train and gate require both classes")
    base = fit(config, x, data.labels, original, labeled_original)
    threshold = threshold_from_validation(data.labels[historical], base.score(x[historical]))
    reference_scores = base.score(x[original])
    degree = np.bincount(data.edges[1], minlength=len(data.ids))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    directory = Path(config.results) / f"adapt-{stamp}-{uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    json_write(directory / "config.json", {
        **asdict(config), "simulated_delay": delay, "periodicity": periodicity,
        "ks_threshold": drift_threshold, "promotion_min_recent_ap_gain": 0.005,
        "development_only": development, "train_end": train_end, "gate_end": gate_end,
        "final_window": final_window,
    })
    json_write(directory / "dataset_manifest.json", data.manifest)
    joblib.dump(base, directory / "base.joblib")
    drift_events, decisions, records, results = [], [], [], {}
    view = list(snapshots(data, cutoff=final_window))
    policies = (*POLICIES, "periodic_ungated") if development else POLICIES
    for policy in policies:
        active = base
        version = "base"
        windows = {}
        for snap in view:
            step = snap.step
            if step <= gate_end:
                continue
            rows = snap.rows
            scores = active.score(x[rows])
            records.extend({"policy": policy, "step": step, "tx_id": int(data.ids[row]),
                            "score": float(score), "version": version}
                           for row, score in zip(rows, scores))
            label_cutoff = step - delay
            drift = {
                "policy": policy, "step": step, "version": version,
                "prediction_ks": _shift(reference_scores, scores),
                "feature_ks": _shift(x[original, 0], x[rows, 0]),
                "indegree_ks": _shift(degree[original], degree[rows]),
            }
            # Time index has deterministic drift and is monitored descriptively.
            drift["alert"] = max(drift["prediction_ks"], drift["indegree_ks"]) >= drift_threshold
            drift_events.append(drift)
            trigger = (policy in {"periodic", "periodic_history", "periodic_ungated", "replay"}
                       and (step - gate_end) % periodicity == 0
                       or policy == "drift" and drift["alert"])
            if not trigger or label_cutoff < gate_end + 3:
                continue
            known = (data.labels >= 0) & (data.steps <= label_cutoff)
            recent = known & (data.steps > label_cutoff - 2)
            observed_recent_fit = (data.steps > gate_end) & (data.steps <= label_cutoff - 2)
            if not np.any(observed_recent_fit):
                continue
            if policy == "replay":
                rng = np.random.default_rng(config.seed + step)
                old_rows = np.flatnonzero(labeled_original)
                replay = rng.choice(old_rows, size=min(1024, len(old_rows)), replace=False)
                observed_recent_fit[replay] = True
            if policy in {"periodic_history", "periodic_ungated", "drift"}:
                observed_recent_fit |= original
            candidate_labels = observed_recent_fit & known
            if any(np.unique(data.labels[mask]).size != 2 for mask in (candidate_labels, recent)):
                decisions.append({"policy": policy, "step": step, "decision": "insufficient_classes"})
                continue
            candidate = fit(config, x, data.labels, observed_recent_fit, candidate_labels)
            incumbent_hist = _quality(active, x, data.labels, historical)
            candidate_hist = _quality(candidate, x, data.labels, historical)
            incumbent_recent = _quality(active, x, data.labels, recent)
            candidate_recent = _quality(candidate, x, data.labels, recent)
            promote = policy == "periodic_ungated" or (
                candidate_recent["ap"] >= incumbent_recent["ap"] + 0.005
                and candidate_recent["brier"] <= incumbent_recent["brier"]
                and candidate_hist["ap"] >= incumbent_hist["ap"] - 1e-10
                and candidate_hist["brier"] <= incumbent_hist["brier"]
            )
            candidate_name = f"{policy}-{step}"
            joblib.dump(candidate, directory / f"{candidate_name}.joblib")
            decisions.append({
                "policy": policy, "step": step, "incumbent": version, "candidate": candidate_name,
                "available_label_cutoff": label_cutoff,
                "latest_fit_snapshot": int(data.steps[candidate_labels].max()),
                "recent_window": [label_cutoff - 1, label_cutoff],
                "historical_window": [train_end + 1, gate_end],
                "incumbent_recent": incumbent_recent, "candidate_recent": candidate_recent,
                "incumbent_historical": incumbent_hist, "candidate_historical": candidate_hist,
                "decision": "promoted" if promote else "rejected",
            })
            if promote:
                active, version = candidate, candidate_name
        # Offline evaluation uses immutable, already-generated predictions after simulated label arrival.
        selected = [record for record in records if record["policy"] == policy]
        ids = np.searchsorted(data.ids, [record["tx_id"] for record in selected])
        scores = np.asarray([record["score"] for record in selected])
        labels = data.labels[ids]
        known = labels >= 0
        for step in np.unique(data.steps[ids]):
            mask = known & (data.steps[ids] == step)
            windows[str(step)] = evaluate(labels[mask], scores[mask], threshold, probabilities=scores[mask])
        results[policy] = {"metrics": evaluate(labels[known], scores[known], threshold,
                                              probabilities=scores[known]),
                           "windows": windows, "final_version": version}
    pq.write_table(pa.Table.from_pylist(records), directory / "predictions.parquet")
    json_write(directory / "drift_events.json", drift_events)
    json_write(directory / "decisions.json", decisions)
    json_write(directory / "metrics.json", results)
    return directory
