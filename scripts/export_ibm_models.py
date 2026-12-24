"""Export and verify JSON-only IBM inference artifacts from trusted local runs."""
import argparse
from pathlib import Path
import json

import joblib
import numpy as np
from scipy.special import expit

from argus.ibm_scoring import MODELS, atomic_json, model, predict


def export(root, data):
    target = root / "inference"
    target.mkdir(parents=True, exist_ok=True)
    x = np.load(data / "features.npy", mmap_mode="r", allow_pickle=False)
    sample = np.load(data / "validation.npy", allow_pickle=False)[:4096]
    for name, features in MODELS.items():
        run = root / name
        estimator = joblib.load(run / "model.joblib")
        scaler, classifier = tuple(estimator)
        source_scores = estimator.decision_function(x[sample][:, features])
        weights = classifier.coef_[0] / scaler.scale_
        bias = classifier.intercept_[0] - scaler.mean_ @ weights
        calibration = run / "calibration.joblib"
        if calibration.exists():
            calibrator = joblib.load(calibration)
            standardizer, classifier = tuple(calibrator)
            source_probability = calibrator.predict_proba(source_scores.reshape(-1, 1))[:, 1]
            slope = classifier.coef_[0, 0] / standardizer.scale_[0]
            offset = classifier.intercept_[0] - slope * standardizer.mean_[0]
        else:
            source_probability = expit(source_scores)
            slope, offset = 1.0, 0.0
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        record = {"id": name, "feature_indices": features, "weights": weights.tolist(),
                  "bias": float(bias), "probability_slope": float(slope), "probability_bias": float(offset),
                  "calibrated": calibration.exists(), "threshold": metrics["threshold"]}
        scores, probability, _ = predict(record, x[sample])
        np.testing.assert_allclose(scores, source_scores, atol=4e-6)
        np.testing.assert_allclose(probability, source_probability, atol=1e-6)
        atomic_json(target / (name + ".json"), record)
        model(target, name)
        print(f"{name}: {len(sample)} validation predictions matched", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/ibm-hi-small-phase2"))
    parser.add_argument("--data", type=Path, default=Path("datasets/processed/ibm-hi-small-phase2"))
    args = parser.parse_args()
    export(args.runs, args.data)
