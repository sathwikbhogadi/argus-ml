"""Train and evaluate a frozen configuration with uniquely identified artifacts."""

from contextlib import nullcontext
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
import platform
from time import perf_counter
from uuid import uuid4
from importlib.metadata import version

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from argus.calibration import Platt, entropy
from argus.config import Experiment, HARDWARE
from argus.data.adapters.elliptic import Elliptic, load
from argus.evaluation import evaluate, threshold_from_validation
from argus.graph import snapshots
from argus.models import MODELS
from argus.models import baselines
from argus.resources import nvidia_memory_samples, peak_rss
from argus.utils import digest, json_write, now, sha256


def _coverage(data, masks: dict[str, np.ndarray]) -> dict:
    return {
        name: {"known": int(mask.sum()), "positive": int(data.labels[mask].sum()),
               "negative": int(np.count_nonzero(data.labels[mask] == 0))}
        for name, mask in masks.items()
    }


def labeled_subset(y: np.ndarray, eligible: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    if fraction == 1:
        return eligible
    rng = np.random.default_rng(seed)
    selected = np.zeros(len(eligible), dtype=bool)
    for label in (0, 1):
        candidates = np.flatnonzero(eligible & (y == label))
        count = max(1, int(len(candidates) * fraction))
        selected[rng.choice(candidates, size=count, replace=False)] = True
    return selected


def _prediction_table(data, visible, masks, scores, raw, calibrated):
    select = np.flatnonzero(visible)
    split = np.full(len(data.ids), "unlabeled", dtype=object)
    for name, mask in masks.items():
        split[mask] = name
    table = {
        "tx_id": data.ids[select], "step": data.steps[select],
        "label": data.labels[select], "split": split[select], "score": scores[select],
        "raw_score": raw[select],
    }
    if calibrated is not None:
        table["probability"] = calibrated[select]
        table["uncertainty"] = entropy(calibrated[select])
    return pa.table(table)


def train(config: Experiment, *, final: bool = False, data: Elliptic | None = None) -> Path:
    if config.model not in MODELS:
        raise ValueError(f"Unknown model {config.model!r}")
    if not final and config.protocol == "benchmark":
        raise ValueError("Benchmark uses a fixed configuration and requires explicit --final")
    spec = MODELS[config.model]
    if config.max_incoming_edges is not None and spec.family != "graph":
        raise ValueError("Incoming edge sampling applies to graph models")
    if config.pretrain_epochs and spec.family != "graph":
        raise ValueError("Masked feature pretraining applies to graph encoders")
    if config.supervised_fraction != 1 and spec.score != "classifier":
        raise ValueError("Only classifiers accept a limited-label training fraction")
    if (HARDWARE[config.profile].device == "cuda" and spec.family in {"classical", "anomaly"}
            and config.model != "xgboost"):
        raise ValueError("This baseline executes on CPU. Select cpu_smoke explicitly.")
    config_id = digest({**asdict(config), "final": final})
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    directory = Path(config.results) / f"{stamp}-{config_id[:10]}-{uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    json_write(directory / "config.json", {**asdict(config), "final": final})
    try:
        if data is None:
            data = load(Path(config.raw), fixture=config.fixture, provider_version=config.provider_version)
        _train(config, spec, directory, config_id, final, data)
    except Exception as error:
        json_write(directory / "error_log.json", {
            "type": type(error).__name__, "message": str(error), "recorded_at": now(),
        })
        raise
    json_write(directory / "error_log.json", [])
    return directory


def _train(config, spec, directory, config_id: str, final: bool, data: Elliptic) -> None:
    from argus.holdout import require_open_holdout

    if final:
        require_open_holdout(data.manifest)
    x, feature_names = data.inputs(config.protocol, config.feature_view)
    masks = data.masks(config.protocol)
    if not final:
        masks.pop("test")
    if config.protocol == "benchmark":
        masks.pop("validation")
    coverage = _coverage(data, masks)
    for split, counts in coverage.items():
        if not counts["positive"] or not counts["negative"]:
            raise ValueError(f"Both known classes are required in {split}: {counts}")
    observed_train = data.steps <= (30 if config.protocol == "prospective" else 34)
    fit_labels = labeled_subset(data.labels, masks["train"], config.supervised_fraction, config.seed)
    cutoff = 49 if final else 34
    visible = data.steps <= cutoff
    local_features = x[visible]
    environment = {
        "platform": platform.platform(), "python": platform.python_version(),
        "numpy": version("numpy"), "scikit_learn": version("scikit-learn"),
        "pyarrow": version("pyarrow"),
    }
    history = []
    cuda_memory = None
    gpu_samples = []
    inference_device = HARDWARE[config.profile].device
    start = perf_counter()
    if spec.family == "graph":
        import torch
        from argus.models import graph_models

        if HARDWARE[config.profile].device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        network, scaler, history = graph_models.fit(config, data, x, observed_train, fit_labels)
        trained = perf_counter()
        raw, latencies = graph_models.score(network, scaler, config, data, x, cutoff=cutoff)
        artifact = directory / "weights.pt"
        torch.save(network.state_dict(), artifact)
        _write_scaler(directory, scaler)
        _torch_environment(torch, environment, config)
        if HARDWARE[config.profile].device == "cuda":
            cuda_memory = torch.cuda.max_memory_allocated()
    elif spec.family == "neural":
        import torch
        from argus.models import autoencoder

        if HARDWARE[config.profile].device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        reconstruction, history = autoencoder.fit(config, x, observed_train)
        trained = perf_counter()
        raw, latencies = _batch_scores(reconstruction, data, x, cutoff, visible)
        artifact = directory / "weights.pt"
        torch.save(reconstruction.model.state_dict(), artifact)
        _write_scaler(directory, reconstruction.scaler)
        np.save(directory / "anomaly_reference.npy", reconstruction.reference, allow_pickle=False)
        _torch_environment(torch, environment, config)
        if HARDWARE[config.profile].device == "cuda":
            cuda_memory = torch.cuda.max_memory_allocated()
    else:
        monitor = (nvidia_memory_samples() if config.model == "xgboost" and inference_device == "cuda"
                   else nullcontext([]))
        with monitor as gpu_samples:
            baseline = baselines.fit(config, x, data.labels, observed_train, fit_labels)
            trained = perf_counter()
        if config.model == "xgboost":
            environment["xgboost"] = version("xgboost")
            environment["xgboost_fit_device"] = baselines.xgboost_device(baseline.model)
            # Scoring and the local sklearn checkpoint use the host NumPy arrays.
            baseline.model.set_params(device="cpu")
            inference_device = "cpu"
        raw, latencies = _batch_scores(baseline, data, x, cutoff, visible)
        artifact = directory / "model.joblib"
        joblib.dump(baseline, artifact)

    if not np.isfinite(raw[visible]).all():
        raise ValueError("Model produced nonfinite scores")
    validation = masks.get("validation")
    if validation is not None and min(coverage["validation"][key] for key in ("positive", "negative")) < 5:
        raise ValueError("Prospective threshold and calibration require at least five examples of each class")
    calibrator = None
    probability = None
    scores = raw
    if validation is not None and spec.score == "classifier" and config.calibrate:
        calibrator = Platt.fit(raw[validation], data.labels[validation])
        probability = np.full(len(raw), np.nan)
        probability[visible] = calibrator.predict(raw[visible])
        scores = probability
    decision = 0.5 if spec.score == "classifier" else 0.95
    if validation is not None:
        decision = threshold_from_validation(data.labels[validation], scores[validation])
    evaluation_probability = (
        probability if probability is not None else raw if spec.score == "classifier" else None
    )

    def subset(mask, *, curves=False):
        return evaluate(
            data.labels[mask], scores[mask], decision,
            probabilities=None if evaluation_probability is None else evaluation_probability[mask],
            curves=curves,
        )

    output = {name: subset(mask, curves=True) for name, mask in masks.items() if name != "train"}
    evaluation_mask = masks["test"] if final else masks["validation"]
    output["by_snapshot"] = {
        str(step): subset(evaluation_mask & (data.steps == step))
        for step in np.unique(data.steps[evaluation_mask])
    }
    if probability is not None:
        raw_threshold = threshold_from_validation(data.labels[validation], raw[validation])
        output["uncalibrated"] = {
            name: evaluate(data.labels[mask], raw[mask], raw_threshold, probabilities=raw[mask])
            for name, mask in masks.items() if name != "train"
        }
    json_write(directory / "environment.json", environment)
    json_write(directory / "dataset_manifest.json", data.manifest)
    json_write(directory / "split_manifest.json", {
        "protocol": config.protocol, "train": [1, int(data.steps[observed_train].max())],
        "validation": [31, 34] if validation is not None else None,
        "test": [35, 49] if final else None, "coverage": coverage,
        "used_supervised_training_labels": _coverage(data, {"train": fit_labels})["train"]
        if spec.score == "classifier" else None,
    })
    model = {
        "run_id": directory.name, "config_id": config_id, "created_at": now(),
        "model": config.model, "protocol": config.protocol, "fixture": config.fixture,
        "graph_backend": config.graph_backend if spec.family == "graph" else None,
        "checkpoint": artifact.name, "checkpoint_sha256": sha256(artifact),
        "auxiliary_sha256": {
            name: sha256(directory / name) for name in ("scaler.json", "anomaly_reference.npy")
            if (directory / name).is_file()
        },
        "score_type": "training_percentile" if spec.score == "anomaly"
        else "platt_probability" if probability is not None else "classifier_score",
        "calibrator": asdict(calibrator) if calibrator else None,
        "threshold": decision, "feature_names": feature_names, "data_cutoff": cutoff,
    }
    json_write(directory / "training_history.json", history)
    json_write(directory / "metrics.json", output)
    json_write(directory / "resource_usage.json", {
        "training_seconds": trained - start, "peak_process_rss_bytes": peak_rss(),
        "peak_gpu_allocated_bytes": cuda_memory, "rows_scored": len(local_features),
        "device_wide_gpu_memory_mib": {"samples": len(gpu_samples), "first": gpu_samples[0],
                                       "max_sample": max(gpu_samples)} if gpu_samples else None,
        "directed_edges_available": int(np.count_nonzero(data.steps[data.edges[0]] <= cutoff)),
        "checkpoint_bytes": artifact.stat().st_size, "device": HARDWARE[config.profile].device,
        "inference_device": inference_device,
        "snapshot_inference_seconds": {
            str(percentile): float(np.percentile(latencies, percentile))
            for percentile in (50, 95, 99)
        },
        "inference_rows_per_second": len(local_features) / sum(latencies),
    })
    pq.write_table(_prediction_table(data, visible, masks, scores, raw, probability),
                   directory / "predictions.parquet")
    json_write(directory / "model_metadata.json", model)


def _batch_scores(model, data, x, cutoff, visible):
    raw = np.full(len(x), np.nan, dtype=np.float64)
    latencies = []
    for snapshot in snapshots(data, cutoff=cutoff):
        started = perf_counter()
        raw[snapshot.rows] = model.score(x[snapshot.rows])
        latencies.append(perf_counter() - started)
    if not np.isfinite(raw[visible]).all():
        raise ValueError("Nonfinite baseline scores")
    return raw, latencies


def _write_scaler(directory, scaler) -> None:
    json_write(directory / "scaler.json",
               {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()})


def _torch_environment(torch, environment, config) -> None:
    environment["torch"] = str(torch.__version__)
    environment["torch_cuda_runtime"] = torch.version.cuda
    if MODELS[config.model].family == "graph" and config.graph_backend == "pyg":
        environment["torch_geometric"] = version("torch-geometric")
    if HARDWARE[config.profile].device == "cuda":
        environment["gpu"] = torch.cuda.get_device_name()
