"""Exploratory IBM anomaly fusion using chronological validation subsets."""
import argparse
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from argus.evaluation import evaluate, threshold_from_validation
from argus.utils import json_write
from scripts.benchmark_ibm_phase2 import peak_rss


def run(runs, data):
    x, y, times, validation, test = [
        np.load(data/f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in ("features", "labels", "times", "validation", "test")]
    validation_times = times[validation]
    cutoff = np.partition(validation_times, len(validation_times)//2)[len(validation_times)//2]
    fit = validation_times < cutoff
    if np.unique(y[validation][fit]).size != 2 or np.unique(y[validation][~fit]).size != 2:
        raise ValueError("Validation halves must both contain positive and negative rows")
    logistic = joblib.load(runs/"logistic-17"/"model.joblib")
    current = logistic.decision_function(x[validation])
    for seed in (17, 29, 41):
        target = runs/f"fusion-logistic-isolation-{seed}"
        target.mkdir(exist_ok=False)
        started = perf_counter()
        directory = runs/f"isolation-{seed}"
        isolation = joblib.load(directory/"model.joblib")
        validation_scores = np.column_stack((current, -isolation.score_samples(x[validation])))
        fusion = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
        validation_labels = y[validation]
        fusion.fit(validation_scores[fit], validation_labels[fit])
        threshold = threshold_from_validation(validation_labels[~fit],
                                               fusion.predict_proba(validation_scores[~fit])[:, 1])
        training = perf_counter()-started
        started = perf_counter()
        raw = np.column_stack((logistic.decision_function(x[test]), -isolation.score_samples(x[test])))
        score = fusion.predict_proba(raw)[:, 1]
        inference = perf_counter()-started
        metrics = evaluate(y[test], score, threshold, probabilities=score,
                           budgets=(10, 50, 100, 1000), curves=True)
        pq.write_table(pa.table({"row": test, "time": times[test], "simulator_label": y[test],
                                  "probability": score}), target/"predictions.parquet", compression="zstd")
        joblib.dump(fusion, target/"model.joblib")
        json_write(target/"metrics.json", {
            "model": "fusion-logistic-isolation", "seed": seed, "metrics": metrics,
            "threshold": threshold, "validation_boundary": int(cutoff),
            "weights_on_standardized_scores": fusion[-1].coef_[0].tolist(),
            "training_seconds": training, "inference_seconds": inference,
            "test_rows_per_second": len(test)/inference, "process_peak_working_set_bytes": peak_rss(),
            "scope": "Exploratory fusion. First validation half fits fusion; later half selects threshold.",
        })
        print(seed, metrics["ap"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("datasets/processed/ibm-hi-small-phase2"))
    cli.add_argument("--runs", type=Path, default=Path("results/ibm-hi-small-phase2"))
    args = cli.parse_args()
    with threadpool_limits(limits=3):
        run(args.runs, args.data)
