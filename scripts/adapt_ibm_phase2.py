"""Prequential IBM adaptation with delayed simulator labels and matched gates."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from argus.evaluation import evaluate, threshold_from_validation
from argus.utils import json_write
from scripts.benchmark_ibm_phase2 import peak_rss

DAY = 86400
DELAY = 2 * DAY
POLICIES = ("frozen", "periodic", "drift", "replay")
SEED = 17
REPLAY_ROWS = 100_000


def psi(reference, present):
    """Smoothed PSI over training-derived deciles, evaluated on observed features."""
    epsilon = 0.5
    values = []
    for col in range(reference.shape[1]):
        edges = np.unique(np.quantile(reference[:, col], np.linspace(0.1, 0.9, 9)))
        bins = np.r_[-np.inf, edges, np.inf]
        before = np.histogram(reference[:, col], bins)[0] + epsilon
        after = np.histogram(present[:, col], bins)[0] + epsilon
        p, q = before / before.sum(), after / after.sum()
        values.append(float(np.sum((p-q)*np.log(p/q))))
    return values


def run(data, output):
    if output.exists():
        raise FileExistsError(output)
    start = time.perf_counter()
    x, y, times, train, validation, test = [
        np.load(data / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in ("features", "labels", "times", "train", "validation", "test")]
    scaler = StandardScaler().fit(x[train])
    rng = np.random.default_rng(SEED)
    reference = x[rng.choice(train, min(REPLAY_ROWS, len(train)), replace=False)]
    anchored_replay = rng.choice(train, min(REPLAY_ROWS, len(train)), replace=False)
    estimator = SGDClassifier(loss="log_loss", alpha=0.0001, random_state=SEED, max_iter=15,
                              tol=None, average=True)
    estimator.fit(scaler.transform(x[train]), y[train])
    active = {policy: deepcopy(estimator) for policy in POLICIES}
    previous = {policy: [] for policy in POLICIES}
    historical = scaler.transform(x[validation])
    base_score = estimator.predict_proba(historical)[:, 1]
    thresholds = {policy: threshold_from_validation(y[validation], base_score) for policy in POLICIES}
    historical_base = evaluate(y[validation], base_score, 0.5, probabilities=None)["ap"]
    first = int(times[test].min())
    windows = (times[test] - first) // DAY
    groups = [test[windows == i] for i in range(int(windows.max()) + 1)]
    windows_report = []
    prediction_rows = {policy: [] for policy in POLICIES}
    prediction_scores = {policy: [] for policy in POLICIES}
    for index, rows in enumerate(groups):
        if not len(rows):
            continue
        start_time = first + index * DAY
        available_after_prediction = start_time + DAY - DELAY
        # Fully mature windows maintain a common recent gate for all candidates.
        mature = [i for i in range(index)
                  if len(groups[i]) and int(times[groups[i]].max()) < available_after_prediction]
        novel = x[rows]
        differences = psi(reference, novel)
        alert = max(differences) >= 0.2
        window = {"index": index, "start": start_time, "rows": len(rows),
                  "psi": differences, "feature_alert": alert, "policies": {}}
        for policy in POLICIES:
            deployed = active[policy]
            probabilities = deployed.predict_proba(scaler.transform(novel))[:, 1]
            prediction_rows[policy].append(rows)
            prediction_scores[policy].append(probabilities)
            info = {"metrics_after_label_reveal": evaluate(y[rows], probabilities, thresholds[policy],
                                                           probabilities=probabilities),
                    "version_before_update": len(previous[policy])}
            window["policies"][policy] = info
        for policy in POLICIES:
            info = window["policies"][policy]
            triggered = policy in {"periodic", "replay"} or (policy == "drift" and alert)
            if not triggered or len(mature) < 2:
                info["decision"] = "no update opportunity"
                continue
            recent = groups[mature[-1]]
            training_windows = np.concatenate([groups[i] for i in mature[:-1]])
            if (np.unique(y[recent]).size != 2 or
                    int(times[training_windows].max()) >= min(int(times[recent].min()), available_after_prediction)):
                info["decision"] = "gate lacks valid previously revealed data"
                continue
            if policy == "replay":
                candidate = deepcopy(active[policy])
                incremental = np.concatenate((groups[mature[-2]], anchored_replay))
                incremental = rng.permutation(incremental)
                candidate.partial_fit(scaler.transform(x[incremental]), y[incremental])
            else:
                refit = np.concatenate((train, training_windows))
                candidate = deepcopy(estimator)
                candidate.fit(scaler.transform(x[refit]), y[refit])
            old = active[policy]
            transformed = scaler.transform(x[recent])
            before, after = [evaluate(y[recent], model.predict_proba(transformed)[:, 1],
                                       0.5, probabilities=None)["ap"] for model in (old, candidate)]
            hist_score = candidate.predict_proba(historical)[:, 1]
            hist = evaluate(y[validation], hist_score, 0.5, probabilities=None)["ap"]
            old_hist = evaluate(y[validation], old.predict_proba(historical)[:, 1],
                                0.5, probabilities=None)["ap"]
            accepted = after > before and hist >= max(historical_base, old_hist)
            info.update(decision="promoted" if accepted else "rejected", latest_label_boundary=available_after_prediction,
                        recent_window=mature[-1], last_candidate_training_time=int(times[training_windows].max()),
                        recent_ap_before=before, recent_ap_candidate=after, historical_ap_candidate=hist,
                        historical_ap_deployed=old_hist, forgetting_from_initial=historical_base-hist)
            if accepted:
                previous[policy].append((old, thresholds[policy]))
                active[policy] = candidate
                thresholds[policy] = threshold_from_validation(y[validation], hist_score)
        windows_report.append(window)
        print(f"Window {index}: {len(rows):,} scored, {len(mature)} label-mature windows", flush=True)
    aggregates = {}
    for name in POLICIES:
        rows = np.concatenate(prediction_rows[name])
        scores = np.concatenate(prediction_scores[name])
        aggregates[name] = evaluate(y[rows], scores, 0.5, probabilities=scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    json_write(output, {"policies": aggregates, "windows": windows_report, "label_delay_hours": 48,
                        "initial_historical_ap": historical_base, "duration_seconds": time.perf_counter()-start,
                        "process_peak_working_set_bytes": peak_rss(),
                        "aggregate_operating_threshold": 0.5,
                        "historical_baseline": "SGD logistic; fixed historical validation AP promotion gate"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/processed/ibm-hi-small-phase2"))
    parser.add_argument("--output", type=Path, default=Path("results/ibm-hi-small-phase2/continual.json"))
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        run(args.data, args.output)
