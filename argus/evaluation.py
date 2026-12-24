"""Rare-event and calibration metrics for known-label populations."""

import numpy as np
from sklearn import metrics


def threshold_from_validation(y: np.ndarray, score: np.ndarray) -> float:
    precision, recall, thresholds = metrics.precision_recall_curve(y, score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def evaluate(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    probabilities: np.ndarray | None,
    budgets: tuple[int, ...] = (10, 50, 100),
    curves: bool = False,
) -> dict:
    if not labels.size:
        return {"n": 0}
    prediction = scores >= threshold
    tn, fp, fn, tp = metrics.confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    double_class = np.unique(labels).size == 2
    order = np.argsort(-scores, kind="stable")
    result = {
        "n": int(labels.size), "positives": int(tp + fn), "prevalence": float(labels.mean()),
        "ap": float(metrics.average_precision_score(labels, scores)) if double_class else None,
        "roc_auc": float(metrics.roc_auc_score(labels, scores)) if double_class else None,
        "precision": float(metrics.precision_score(labels, prediction, zero_division=0)),
        "recall": float(metrics.recall_score(labels, prediction, zero_division=0)),
        "f1": float(metrics.f1_score(labels, prediction, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if fp + tn else None,
        "fnr": float(fn / (fn + tp)) if fn + tp else None,
        "mcc": float(metrics.matthews_corrcoef(labels, prediction)) if double_class else None,
        "balanced_accuracy": float(((tp / (tp + fn)) + (tn / (tn + fp))) / 2)
        if double_class else None,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "budgets": {},
    }
    for budget in budgets:
        selected = labels[order[:budget]]
        result["budgets"][str(budget)] = {
            "reviewed": int(selected.size), "precision": float(selected.mean()),
            "recall": float(selected.sum() / (tp + fn)) if tp + fn else None,
        }
    if probabilities is not None:
        calibrated_bins = np.minimum((probabilities * 10).astype(int), 9)
        bins = []
        for index in range(10):
            mask = calibrated_bins == index
            if np.any(mask):
                bins.append({
                    "bin": index, "count": int(mask.sum()),
                    "confidence": float(probabilities[mask].mean()),
                    "frequency": float(labels[mask].mean()),
                })
        result["reliability"] = bins
        result["ece"] = float(sum(
            row["count"] * abs(row["confidence"] - row["frequency"]) for row in bins
        ) / labels.size)
        result["brier"] = float(metrics.brier_score_loss(labels, probabilities))
    if curves and double_class:
        precision, recall, _ = metrics.precision_recall_curve(labels, scores)
        fpr, tpr, _ = metrics.roc_curve(labels, scores)

        def points(x, y):
            indices = np.linspace(0, len(x) - 1, min(len(x), 251), dtype=int)
            return [{"x": float(x[index]), "y": float(y[index])} for index in indices]

        result["curves"] = {"pr": points(recall[::-1], precision[::-1]), "roc": points(fpr, tpr)}
    return result
