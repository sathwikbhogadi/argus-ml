"""Fixed, resumable IBM HI-Small comparisons. Each model and seed owns its run."""
import argparse
import ctypes
import json
import platform
import time
import tomllib
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import expit, logit
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from argus.evaluation import evaluate, threshold_from_validation
from argus.utils import json_write

MODELS = ("constant", "logistic-local", "logistic", "forest", "isolation",
          "xgboost", "mlp-local", "mlp", "autoencoder", "event-gru")
LOCAL = [0, 1, 4]


def peak_rss():
    if platform.system() == "Windows":
        class Counters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak", "current", "quota_peak_paged", "quota_paged",
                    "quota_peak_nonpaged", "quota_nonpaged", "pagefile", "peak_pagefile")
            ]

        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess
        handle.restype = ctypes.c_void_p
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32]
        if query(handle(), ctypes.byref(counters), counters.size):
            return counters.peak
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def neural(estimator, config, output, x, y, train, seed, event_history=None):
    import torch
    from torch import nn

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this GPU protocol")
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    scaler = StandardScaler().fit(x[train])
    device = torch.device("cuda")
    batch_size = config["neural_batch_size"]
    autoencoder = estimator == "autoencoder"
    width = x.shape[1]
    if event_history is not None:
        class EventClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.memory = nn.GRU(event_history.shape[2], 16, batch_first=True)
                self.head = nn.Sequential(nn.Linear(width + 16, 32), nn.SiLU(), nn.Linear(32, 1))

            def forward(self, current, history):
                _, state = self.memory(history)
                return self.head(torch.cat((current, state[0]), dim=1))

        model = EventClassifier()
    elif autoencoder:
        model = nn.Sequential(nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, 2),
                              nn.Linear(2, 24), nn.SiLU(), nn.Linear(24, width))
    else:
        model = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 16),
                              nn.SiLU(), nn.Linear(16, 1))
    model.to(device)

    def forward(features, rows):
        if event_history is None:
            return model(features)
        history = torch.from_numpy(event_history[rows]).to(device)
        return model(features, history)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_function = nn.MSELoss() if autoencoder else nn.BCEWithLogitsLoss()
    checkpoint = output / "training.pt"
    epochs = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        epochs = state["epochs"]
    training_start = time.perf_counter()
    for epoch in range(len(epochs), config["neural_epochs"]):
        model.train()
        order = np.random.default_rng(seed + epoch * 100003).permutation(train)
        total = 0.0
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            observations = torch.from_numpy(scaler.transform(x[rows])).to(device)
            target = observations if autoencoder else torch.from_numpy(y[rows].astype("float32")).to(device)
            opt.zero_grad(set_to_none=True)
            prediction = forward(observations, rows)
            loss = loss_function(prediction if autoencoder else prediction[:, 0], target)
            loss.backward()
            opt.step()
            total += loss.detach().item() * len(rows)
        epochs.append({"epoch": epoch + 1, "loss": total / len(train)})
        pending = checkpoint.with_suffix(".pending")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epochs": epochs}, pending)
        pending.replace(checkpoint)
        print(f"{estimator}/{seed} epoch {epoch + 1}: {epochs[-1]['loss']:.7f}", flush=True)
    torch.cuda.synchronize()
    duration = time.perf_counter() - training_start
    model.eval()

    def score(index):
        results = []
        with torch.inference_mode():
            for start in range(0, len(index), batch_size):
                rows = index[start:start + batch_size]
                observations = torch.from_numpy(scaler.transform(x[rows])).to(device)
                prediction = forward(observations, rows)
                value = (prediction - observations).square().mean(dim=1) if autoencoder else prediction[:, 0]
                results.append(value.cpu().numpy())
        return np.concatenate(results)

    joblib.dump(scaler, output / "scaler.joblib")
    return score, duration, epochs, torch


def run(data, target, model, seed, config_path):
    config = tomllib.loads(config_path.read_text(encoding="ascii"))["ibm-hi-small"]
    if seed not in config["seeds"]:
        raise ValueError("Seed is outside the experiment protocol")
    metadata = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    output = target / f"{model}-{seed}"
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.json"
    if metrics_path.exists():
        print(f"Already complete: {output}", flush=True)
        return
    expected_config = {"model": model, "seed": seed, "dataset_version": metadata["version"],
                       "protocol": config}
    config_copy = output / "config.json"
    if config_copy.exists() and json.loads(config_copy.read_text(encoding="utf-8")) != expected_config:
        raise ValueError("Resume requires an identical benchmark configuration and dataset")
    json_write(config_copy, expected_config)
    x, y, times, train, validation, test = [
        np.load(data / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in ("features", "labels", "times", "train", "validation", "test")]
    if model.endswith("-local"):
        x = x[:, LOCAL].copy(order="C")
    estimators = {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)),
        "forest": lambda: RandomForestClassifier(
            n_estimators=config["random_forest_trees"], max_depth=config["random_forest_depth"],
            max_samples=config["random_forest_sample_fraction"], n_jobs=3, random_state=seed),
        "isolation": lambda: IsolationForest(n_estimators=100, n_jobs=3, random_state=seed),
    }
    kind = model.removesuffix("-local")
    history = None
    torch = None
    gpu_backend = None
    started = time.perf_counter()
    if kind in {"mlp", "autoencoder", "event-gru"}:
        event_history = (np.load(data / "event_history.npy", mmap_mode="r", allow_pickle=False)
                         if kind == "event-gru" else None)
        score, training_time, history, torch = neural(
            model, config, output, x, y, train, seed, event_history=event_history)
        gpu_backend = "torch"
    elif model == "constant":
        training_time = 0.0
        prior = float(y[train].mean())

        def score(rows):
            return np.full(len(rows), logit(prior), dtype=np.float64)
    else:
        if model == "xgboost":
            from xgboost import XGBClassifier

            estimator = XGBClassifier(device="cuda", tree_method="hist", n_jobs=3,
                                      max_depth=5, n_estimators=config["xgboost_trees"],
                                      learning_rate=0.15, random_state=seed)
            gpu_backend = "xgboost"
        else:
            estimator = estimators[kind]()
        with threadpool_limits(limits=3):
            if model == "isolation":
                estimator.fit(x[train])
            else:
                estimator.fit(x[train], y[train])
        training_time = time.perf_counter() - started
        if model == "xgboost":
            booster_config = json.loads(estimator.get_booster().save_config())
            if not booster_config["learner"]["generic_param"]["device"].startswith("cuda"):
                raise RuntimeError("XGBoost did not train on CUDA")
        joblib.dump(estimator, output / "model.joblib")

        def score(rows):
            if model == "isolation":
                return -estimator.score_samples(x[rows])
            if model == "xgboost":
                return estimator.predict(x[rows], output_margin=True)
            if kind == "logistic":
                return estimator.decision_function(x[rows])
            return logit(np.clip(estimator.predict_proba(x[rows])[:, 1], 1e-8, 1 - 1e-8))

    is_anomaly = model in {"isolation", "autoencoder"}
    with threadpool_limits(limits=3):
        val_score = score(validation)
        tick = time.perf_counter()
        test_score = score(test)
        latency = time.perf_counter() - tick
        threshold = threshold_from_validation(y[validation], val_score)
        calibration = None
        if model != "constant":
            scaler = StandardScaler().fit(val_score.reshape(-1, 1))
            transformed = scaler.transform(val_score.reshape(-1, 1))
            mapper = LogisticRegression(max_iter=200).fit(transformed, y[validation])
            if mapper.coef_[0, 0] > 0:
                calibration = make_pipeline(scaler, mapper)
                joblib.dump(calibration, output / "calibration.joblib")
        if calibration is not None:
            probability = calibration.predict_proba(test_score.reshape(-1, 1))[:, 1]
        elif not is_anomaly:
            probability = expit(test_score)
        else:
            probability = None
        options = {"curves": True, "budgets": tuple(config["review_budgets"])}
        metrics = evaluate(y[test], test_score, threshold, probabilities=probability, **options)
        if not is_anomaly and calibration is not None:
            metrics["uncalibrated"] = evaluate(
                y[test], test_score, threshold, probabilities=expit(test_score))
        points = metrics["curves"]["pr"]
        metrics["plot_pr_area_approx"] = float(np.trapezoid(
            [p["y"] for p in points], [p["x"] for p in points]))
    prediction = {"row": test, "time": times[test], "simulator_label": y[test], "score": test_score}
    if probability is not None:
        p = np.clip(probability, 1e-12, 1 - 1e-12)
        prediction["probability"] = probability
        prediction["predictive_entropy"] = -(p * np.log(p) + (1-p) * np.log1p(-p)) / np.log(2)
    pending = output / "predictions.pending"
    pq.write_table(pa.table(prediction), pending, compression="zstd")
    pending.replace(output / "predictions.parquet")
    gpu = None if torch is None else {
        "allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved(),
        "name": torch.cuda.get_device_name(),
    }
    result = {"model": model, "seed": seed, "threshold": threshold, "metrics": metrics,
              "calibration": "validation Platt" if calibration else None,
              "history": history, "gpu_backend": gpu_backend, "torch_peak_gpu_bytes": gpu,
              "training_seconds": training_time, "inference_seconds": latency,
              "test_rows_per_second": len(test) / latency, "process_peak_working_set_bytes": peak_rss()}
    json_write(metrics_path, result)
    print(f"{model}/{seed}: AP {metrics['ap']:.6f}, train {training_time:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/processed/ibm-hi-small-phase2"))
    parser.add_argument("--target", type=Path, default=Path("results/ibm-hi-small-phase2"))
    parser.add_argument("--models", nargs="+", choices=MODELS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 41])
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/ibm_phase2.toml"))
    args = parser.parse_args()
    for name in args.models:
        seeds = args.seeds[:1] if name in {"constant", "logistic", "logistic-local"} else args.seeds
        for seed in seeds:
            run(args.data, args.target, name, seed, args.config)
