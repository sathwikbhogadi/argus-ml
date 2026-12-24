"""Portable inference for the two fitted IBM AML logistic baselines."""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import expit

from argus.data.adapters import ibm_aml
from argus.utils import now

FEATURES = ("log_received", "log_paid", "log_prior_outgoing", "log_prior_incoming",
            "minute_of_day_fraction")
MODELS = {"logistic-local-17": [0, 1, 4], "logistic-17": [0, 1, 2, 3, 4]}
NAMES = {"logistic-local-17": "Logistic regression · transaction attributes",
         "logistic-17": "Logistic regression · transaction and account history"}


def atomic_json(path: Path, value: dict):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as out:
        json.dump(value, out, allow_nan=False)
        pending = Path(out.name)
    pending.replace(path)


def model(root: Path, identifier: str) -> dict:
    if identifier not in MODELS:
        raise KeyError(identifier)
    record = json.loads((root / (identifier + ".json")).read_text(encoding="utf-8"))
    weights = np.asarray(record["weights"], dtype=np.float64)
    if (record["id"] != identifier or record["feature_indices"] != MODELS[identifier]
            or weights.shape != (len(MODELS[identifier]),) or not np.isfinite(weights).all()
            or not np.isfinite([record["bias"], record["probability_slope"],
                                record["probability_bias"], record["threshold"]]).all()
            or record["probability_slope"] <= 0):
        raise ValueError("Invalid numeric IBM model")
    return record


def models(root: Path) -> list[dict]:
    choices = []
    for identifier in MODELS:
        try:
            record = model(root, identifier)
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            continue
        choices.append({"id": identifier, "name": NAMES[identifier], "task": "transaction",
                        "dataset": "ibm-aml", "calibrated": record["calibrated"]})
    return choices


def predict(record: dict, features: np.ndarray):
    selected = features[:, record["feature_indices"]]
    contributions = selected * np.asarray(record["weights"], dtype=np.float64)
    scores = contributions.sum(axis=1) + record["bias"]
    p = expit(scores * record["probability_slope"] + record["probability_bias"])
    safe = np.clip(p, 1e-12, 1 - 1e-12)
    entropy = -(safe * np.log(safe) + (1-safe) * np.log1p(-safe)) / np.log(2)
    return scores, p, entropy


def account_graph(endpoints: np.ndarray, times: np.ndarray, row: int, limit: int = 16) -> dict:
    index = row - 1
    if not 0 <= index < len(times) or not 1 <= limit <= 32:
        raise ValueError("Invalid case row or graph limit")
    sender, recipient = endpoints[:, index]
    related = np.flatnonzero((times < times[index]) & (
        (endpoints[0] == sender) | (endpoints[1] == sender)
        | (endpoints[0] == recipient) | (endpoints[1] == recipient)))
    ordered = related[np.lexsort((related, -times[related]))[:limit]]
    display = np.r_[index, ordered]
    edges = [{"source": str(left), "target": str(right), "relation": "simulated transaction",
              "row": int(i + 1), "timestamp_epoch": int(times[i]), "case_transaction": bool(i == index)}
             for i, (left, right) in zip(display, endpoints[:, display].T)]
    nodes = [{"id": str(account), "risk": None, "step": 0}
             for account in np.unique(endpoints[:, display])]
    return {"center": str(sender), "nodes": nodes, "edges": edges, "truncated": len(related) > limit}


ANALYSIS_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError, MemoryError)


def analyze(source: Path, directory: Path, record: dict):
    status_path = directory / "job.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    try:
        status.update(state="running", stage="Constructing transaction features")
        atomic_json(status_path, status)
        table, manifest = ibm_aml.load(source)
        features, _labels, times = ibm_aml.arrays(table)
        endpoints, _ = ibm_aml.account_endpoints(table)
        del table
        status.update(stage="Scoring rows", processed=0)
        atomic_json(status_path, status)
        selected = []
        flagged_total = 0
        with (directory / "results.pending").open("w", newline="", encoding="utf-8") as exported:
            writer = csv.writer(exported)
            writer.writerow(["source_row", "timestamp_epoch", "raw_model_score", "probability_estimate",
                             "calibrated", "predictive_entropy", "review_recommended", "model_version"])
            for start in range(0, len(features), 50_000):
                values = features[start:start + 50_000]
                scores, probability, uncertainty = predict(record, values)
                flagged = scores >= record["threshold"]
                flagged_total += int(flagged.sum())
                for i in range(len(scores)):
                    writer.writerow([start + i + 1, int(times[start + i]), float(scores[i]),
                                     float(probability[i]), record["calibrated"], float(uncertainty[i]),
                                     bool(flagged[i]), record["id"]])
                candidates = np.flatnonzero(flagged)
                take = candidates[np.lexsort((candidates, -scores[candidates]))[:100]]
                for i in take:
                    contributions = [{"feature": FEATURES[feature], "log_odds_contribution": float(value * weight)}
                                     for feature, value, weight in zip(record["feature_indices"],
                                         values[i, record["feature_indices"]], record["weights"])]
                    selected.append({"row": start+int(i)+1, "score": float(scores[i]),
                                     "timestamp_epoch": int(times[start+i]), "probability": float(probability[i]),
                                     "uncertainty": float(uncertainty[i]), "contributions": contributions})
                selected.sort(key=lambda hit: (-hit["score"], hit["row"]))
                del selected[100:]
                status["processed"] = min(start + len(scores), len(features))
                atomic_json(status_path, status)
        status.update(stage="Preparing case neighborhoods")
        atomic_json(status_path, status)
        for hit in selected:
            atomic_json(directory / f"graph-{hit['row']}.json", account_graph(endpoints, times, hit["row"]))
        (directory / "results.pending").replace(directory / "results.csv")
        status.update(state="completed", stage="Completed", completed_at=now(), flagged=flagged_total,
                      processed=manifest["rows"], review_queue=selected,
                      calibrated=record["calibrated"], model_version=record["id"])
        atomic_json(status_path, status)
    except ANALYSIS_ERRORS:
        (directory / "results.pending").unlink(missing_ok=True)
        status.update(state="failed", stage="Batch processing failed")
        atomic_json(status_path, status)
        raise
