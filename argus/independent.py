"""Fixed external-release evaluations with incompatible target semantics kept separate."""

from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from argus.data.adapters import dgraph_fin, ibm_aml
from argus.evaluation import evaluate, threshold_from_validation
from argus.utils import json_write


def chronological_splits(times: np.ndarray) -> dict[str, np.ndarray]:
    """Approximately 60/20/20 by volume, keeping equal timestamps together."""
    ordered = np.sort(times)
    if len(ordered) < 3:
        raise ValueError("Chronological evaluation requires at least three rows")
    first, second = ordered[(len(ordered) * 3) // 5], ordered[(len(ordered) * 4) // 5]
    return {"train": np.flatnonzero(times < first),
            "validation": np.flatnonzero((times >= first) & (times < second)),
            "test": np.flatnonzero(times >= second)}


def run(dataset: str, path: Path, target: Path, *, fixture: bool = False) -> dict:
    if target.exists():
        raise FileExistsError(target)
    if dataset == "ibm-aml":
        table, manifest = ibm_aml.load(path)
        features, labels, times = ibm_aml.arrays(table)
        splits = chronological_splits(times)
        protocol = "Chronological simulation; history counts use strictly earlier events."
    elif dataset == "dgraph-fin":
        data, manifest = dgraph_fin.load(path)
        features, labels, splits = data["x"], data["y"], data["splits"]
        protocol = "Publisher node splits; static supplied attributes; not a chronological analysis."
    else:
        raise ValueError("Independent validation accepts IBM AML or DGraph-Fin. Elliptic++ shares Elliptic lineage.")
    for name, index in splits.items():
        if np.unique(labels[index]).size != 2:
            raise ValueError(f"{name} does not contain both classes under the fixed split")
    train, cal, test = (splits[key] for key in ("train", "validation", "test"))
    prior = float(labels[train].mean())
    outputs = {"constant_training_prior": evaluate(labels[test], np.full(len(test), prior),
                                                     0.5, probabilities=np.full(len(test), prior))}
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, early_stopping=False, random_state=17),
    }
    with threadpool_limits(limits=4):
        for name, estimator in models.items():
            estimator.fit(features[train], labels[train])
            validation_score = estimator.predict_proba(features[cal])[:, 1]
            threshold = threshold_from_validation(labels[cal], validation_score)
            scores = estimator.predict_proba(features[test])[:, 1]
            outputs[name] = evaluate(labels[test], scores, threshold, probabilities=scores, curves=True)
    result = {"manifest": manifest, "fixture": fixture, "protocol": protocol,
              "interpretation": "Retrained within the external release, not transfer from Elliptic.",
              "partitions": {key: {"rows": len(rows), "positives": int(labels[rows].sum())}
                             for key, rows in splits.items()}, "metrics": outputs}
    target.parent.mkdir(parents=True, exist_ok=True)
    json_write(target, result)
    return result
