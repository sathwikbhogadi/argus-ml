"""Rolling development study. This script neither scores nor reads holdout predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from argus.calibration import Platt
from argus.causal import TOPOLOGY_NAMES, topology
from argus.data.adapters.elliptic import load
from argus.evaluation import evaluate, threshold_from_validation
from argus.graph import snapshots
from argus.utils import json_write

FOLDS = ((20, 22, 24), (24, 26, 28), (28, 30, 34))


def ap(labels, scores):
    return float(average_precision_score(labels, scores)) if np.unique(labels).size == 2 else None


def analyze(data):
    steps = data.steps[data.steps <= 34]
    labels = data.labels[data.steps <= 34]
    visible = np.flatnonzero(data.steps <= 34)
    structure = np.empty((len(steps), len(TOPOLOGY_NAMES)), dtype=np.float32)
    connectivity = []
    for snapshot in snapshots(data, cutoff=34):
        rows = np.searchsorted(visible, snapshot.rows)
        n = len(rows)
        structure[rows] = topology(n, snapshot.edges)
        src, dst = snapshot.edges
        adjacent = csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
        count, components = connected_components(adjacent, directed=False, return_labels=True)
        known = labels[rows][labels[rows] >= 0]
        connectivity.append({
            "step": snapshot.step, "nodes": n, "edges": int(len(src)), "weak_components": count,
            "largest_fraction": float(np.bincount(components).max() / n),
            "isolate_fraction": float(np.mean((structure[rows, 0] + structure[rows, 1]) == 0)),
            "known": int(len(known)), "positives": int(known.sum()),
            "prevalence": float(known.mean()) if len(known) else None,
        })
    features = {
        "time_only": steps[:, None], "time_degree": np.column_stack((steps, structure[:, :2])),
        "directed_topology": np.column_stack((steps, structure)),
    }
    folds = []
    for train_end, calibration_end, evaluation_end in FOLDS:
        known = labels >= 0
        train = known & (steps <= train_end)
        cal = known & (steps > train_end) & (steps <= calibration_end)
        valid = known & (steps > calibration_end) & (steps <= evaluation_end)
        y = labels[valid]
        prior = float(labels[train].mean())
        rng = np.random.default_rng(train_end)
        random_ap = [ap(y, rng.random(len(y))) for _ in range(100)]
        results = {
            "constant_training_prior": evaluate(y, np.full(len(y), prior), 0.5,
                                                 probabilities=np.full(len(y), prior)),
            "random_ranking_ap": {"mean": float(np.mean(random_ap)), "sd": float(np.std(random_ap))},
        }
        for name, columns in features.items():
            families = {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=400))}
            if name == "directed_topology":
                families["hist_gradient_boosting"] = HistGradientBoostingClassifier(
                    max_iter=150, max_leaf_nodes=15, min_samples_leaf=30, early_stopping=False,
                    random_state=17,
                )
            for family, model in families.items():
                model.fit(columns[train], labels[train])
                cal_score, validation_score = (
                    model.predict_proba(columns[mask])[:, 1] for mask in (cal, valid)
                )
                platt = Platt.fit(cal_score, labels[cal])
                iso = IsotonicRegression(out_of_bounds="clip").fit(cal_score, labels[cal])
                grouped = {}
                for method, (left, right) in {
                    "raw": (cal_score, validation_score),
                    "platt": (platt.predict(cal_score), platt.predict(validation_score)),
                    "isotonic": (iso.predict(cal_score), iso.predict(validation_score)),
                }.items():
                    grouped[method] = evaluate(y, right, threshold_from_validation(labels[cal], left),
                                               probabilities=right)
                grouped["within_snapshot_ap"] = {
                    str(step): ap(y[steps[valid] == step], validation_score[steps[valid] == step])
                    for step in np.unique(steps[valid])
                }
                grouped["platt_slope"] = float(platt.coefficient)
                results[f"{name}/{family}"] = grouped
        folds.append({
            "train_end": train_end, "calibration_end": calibration_end, "evaluation_end": evaluation_end,
            "labeled_train_prevalence": prior, "labeled_calibration_prevalence": float(labels[cal].mean()),
            "labeled_evaluation_prevalence": float(y.mean()), "labeled_evaluation_count": int(len(y)),
            "topology_ks": {name: float(ks_2samp(structure[steps <= train_end, i],
                                                     structure[(steps > calibration_end) &
                                                               (steps <= evaluation_end), i]).statistic)
                            for i, name in enumerate(TOPOLOGY_NAMES)},
            "comparisons": results,
        })
    return {"dataset_fingerprint": data.manifest["version"], "maximum_snapshot_scored": 34,
            "connectivity": connectivity, "folds": folds}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("datasets/raw/elliptic"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        report = analyze(load(args.raw))
    json_write(args.output, report)


if __name__ == "__main__":
    main()
