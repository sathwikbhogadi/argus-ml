"""Recompute historical decision thresholds from validation rows only."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from argus.calibration import Platt
from argus.evaluation import threshold_from_validation
from argus.inference import document
from argus.utils import json_write, sha256


def run(results: Path, frozen: Path) -> dict:
    history = document(frozen)
    files = history["sha256"]
    changed = [name for name, checksum in files.items()
               if not (results / name).is_file() or sha256(results / name) != checksum]
    if changed:
        raise ValueError(f"{len(changed)} preserved result files are missing or changed")
    checks, convergence = [], []
    for entry in sorted(name for name in files if name.endswith("/model_metadata.json")):
        folder = (results / entry).parent
        dataset = document(folder / "dataset_manifest.json")
        if dataset["version"] != history["data_fingerprint"]:
            continue
        config = document(folder / "config.json")
        metadata = document(folder / "model_metadata.json")
        split = document(folder / "split_manifest.json")
        if config["protocol"] == "prospective":
            columns = pq.read_schema(folder / "predictions.parquet").names
            checked = ["label", "score", "step"]
            if "raw_score" in columns:
                checked.append("raw_score")
            rows = pq.read_table(folder / "predictions.parquet", columns=checked,
                                 filters=[("split", "=", "validation"), ("step", ">=", 31), ("step", "<=", 34)])
            if split["train"][1] != 30 or split["validation"] != [31, 34] or not len(rows):
                raise ValueError(f"Unexpected prospective split in {folder.name}")
            labels, scores = rows["label"].to_numpy(), rows["score"].to_numpy()
            if not np.isin(labels, (0, 1)).all():
                raise ValueError("Unexpected label in the calibration rows")
            threshold_matches = bool(np.isclose(threshold_from_validation(labels, scores), metadata["threshold"],
                                                rtol=1e-7, atol=1e-9))
            fit_matches = None
            if metadata["calibrator"] and "raw_score" in checked:
                fitted = Platt.fit(rows["raw_score"].to_numpy(), labels)
                fit_matches = bool(np.allclose([fitted.coefficient, fitted.intercept],
                                              [metadata["calibrator"]["coefficient"], metadata["calibrator"]["intercept"]],
                                              rtol=1e-6, atol=1e-8))
            checks.append({"run": folder.name, "protocol": config["protocol"],
                           "threshold_matches": threshold_matches, "calibrator_matches": fit_matches,
                           "negative_platt_slope": bool(metadata["calibrator"] and
                                                         metadata["calibrator"]["coefficient"] < 0)})
        else:
            expected = 0.95 if metadata["score_type"] == "training_percentile" else 0.5
            checks.append({"run": folder.name, "protocol": config["protocol"],
                           "threshold_matches": metadata["threshold"] == expected and metadata["calibrator"] is None,
                           "calibrator_matches": None})
        epochs = [item["loss"] for item in document(folder / "training_history.json")
                  if item.get("phase") != "masked_feature_pretraining"]
        if (epochs and config["protocol"] == "prospective" and config["model"] in {"gcn", "temporal"}
                and config.get("feature_view", "default") == "default"):
            convergence.append({"run": folder.name, "model": config["model"], "seed": config["seed"],
                                "epochs": len(epochs), "first_loss": epochs[0], "last_loss": epochs[-1],
                                "best_epoch": int(np.argmin(epochs) + 1)})
    return {"preserved_files_verified": len(files), "selection_checks": checks,
            "convergence": convergence, "scope": "Historical artifacts and validation scores only."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(Path("results"), Path("artifacts/elliptic-historical-result-freeze.json"))
    json_write(args.output, result)
    if any(not row["threshold_matches"] or row["calibrator_matches"] is False
           for row in result["selection_checks"]):
        raise SystemExit("Historical decision audit has mismatches")
