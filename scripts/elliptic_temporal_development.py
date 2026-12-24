"""Matched static, additive temporal and interactive temporal development fits."""

import argparse
from pathlib import Path

import numpy as np

from argus.calibration import Platt
from argus.causal import TOPOLOGY_NAMES, topology
from argus.config import Experiment
from argus.data.adapters.elliptic import load
from argus.evaluation import evaluate, threshold_from_validation
from argus.graph import snapshots
from argus.models.graph_models import fit, score
from argus.utils import json_write
from scripts.elliptic_development import FOLDS, ap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("datasets/raw/elliptic"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data = load(args.raw)
    x = np.zeros((len(data.ids), 1 + len(TOPOLOGY_NAMES)), dtype=np.float32)
    for snapshot in snapshots(data, cutoff=34):
        x[snapshot.rows, 0] = snapshot.step
        x[snapshot.rows, 1:] = topology(len(snapshot.rows), snapshot.edges)
    results = []
    for train_end, cal_end, end in FOLDS:
        observed = data.steps <= train_end
        known = data.labels >= 0
        calibration = known & (data.steps > train_end) & (data.steps <= cal_end)
        validation = known & (data.steps > cal_end) & (data.steps <= end)
        for name, model, interaction in (
            ("static", "gcn", False), ("additive_temporal", "temporal", False),
            ("interactive_temporal", "temporal", True),
        ):
            config = Experiment(model=model, profile="gpu_6gb", epochs=6, seed=17,
                                loss="unweighted", temporal_interaction=interaction)
            network, scaler, history = fit(config, data, x, observed, observed & known)
            raw, latency = score(network, scaler, config, data, x, cutoff=end)
            if np.isfinite(raw[data.steps > end]).any():
                raise ValueError("Unexpected model scores beyond the evaluation cutoff")
            platt = Platt.fit(raw[calibration], data.labels[calibration])
            raw_score, calibrated = raw[validation], platt.predict(raw[validation])
            threshold = threshold_from_validation(data.labels[calibration], platt.predict(raw[calibration]))
            labels, steps = data.labels[validation], data.steps[validation]
            result = {
                "model": name, "history": history, "train_end": train_end, "calibration_end": cal_end,
                "evaluation_end": end, "raw_ap": ap(labels, raw_score), "platt_slope": platt.coefficient,
                "calibrated": evaluate(labels, calibrated, threshold, probabilities=calibrated),
                "within_snapshot_ap": {str(step): ap(labels[steps == step], raw_score[steps == step])
                                       for step in np.unique(steps)},
                "sampling_device": "cuda", "median_snapshot_latency_seconds": float(np.median(latency)),
            }
            results.append(result)
            print(f"{name} evaluation through {end}: raw AP {result['raw_ap']:.4f}", flush=True)
    json_write(args.output, {"dataset_fingerprint": data.manifest["version"], "cutoff": 34,
                             "features": ["step", *TOPOLOGY_NAMES], "seed": 17, "epochs": 6,
                             "results": results})


if __name__ == "__main__":
    main()
