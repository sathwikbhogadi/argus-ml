"""Inductive tabular classifiers and training-distribution anomaly scores."""

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from argus.config import HARDWARE, Experiment


@dataclass
class Baseline:
    name: str
    model: Any
    scaler: StandardScaler
    anomaly_reference: np.ndarray | None = None

    def score(self, x: np.ndarray) -> np.ndarray:
        standardized = self.scaler.transform(x)
        if self.anomaly_reference is not None:
            raw = -self.model.score_samples(standardized)
            return np.searchsorted(self.anomaly_reference, raw, side="right") / len(
                self.anomaly_reference
            )
        return self.model.predict_proba(standardized)[:, 1]


def fit(
    config: Experiment, x: np.ndarray, y: np.ndarray, observed_train: np.ndarray,
    labeled_train: np.ndarray,
) -> Baseline:
    weights = "balanced" if config.loss == "weighted" else None
    threads = HARDWARE[config.profile].threads
    if config.loss == "focal":
        raise ValueError("Focal loss is supported by neural graph models")
    if config.model == "isolation_forest":
        scaler = StandardScaler().fit(x[observed_train])
        train = scaler.transform(x[observed_train])
        isolation = IsolationForest(n_estimators=100, n_jobs=threads, random_state=config.seed)
        isolation.fit(train)
        return Baseline(config.model, isolation, scaler, np.sort(-isolation.score_samples(train)))

    scaler = StandardScaler().fit(x[observed_train])
    train = scaler.transform(x[labeled_train])
    labels = y[labeled_train]
    if config.model == "logistic":
        model = LogisticRegression(class_weight=weights, max_iter=500, random_state=config.seed)
    elif config.model == "random_forest":
        model = RandomForestClassifier(
            n_estimators=100, min_samples_leaf=3, class_weight=weights,
            n_jobs=threads, random_state=config.seed,
        )
    elif config.model == "xgboost":
        from xgboost import XGBClassifier

        ratio = float(np.count_nonzero(labels == 0) / np.count_nonzero(labels == 1))
        model = XGBClassifier(
            n_estimators=100, max_depth=4, tree_method="hist", eval_metric="logloss",
            device=HARDWARE[config.profile].device, n_jobs=threads,
            scale_pos_weight=ratio if weights else 1.0, random_state=config.seed,
        )
    elif config.model == "mlp":
        model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=config.epochs, random_state=config.seed)
        if weights:
            ratio = float(np.count_nonzero(labels == 0) / np.count_nonzero(labels == 1))
            model.fit(train, labels, sample_weight=np.where(labels == 1, ratio, 1.0))
            return Baseline(config.model, model, scaler)
    else:
        raise ValueError(f"Unknown tabular model {config.model!r}")
    model.fit(train, labels)
    if (config.model == "xgboost" and HARDWARE[config.profile].device == "cuda"
            and not xgboost_device(model).startswith("cuda")):
        raise RuntimeError("XGBoost CUDA profile selected but fitted booster reports CPU")
    return Baseline(config.model, model, scaler)


def xgboost_device(model: Any) -> str:
    return json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
