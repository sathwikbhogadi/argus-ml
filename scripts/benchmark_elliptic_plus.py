"""Chronological Elliptic++ wallet benchmarks on the typed incidence graph."""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from argus.elliptic_plus_graph import processed
from argus.evaluation import evaluate, threshold_from_validation
from argus.utils import json_write
from scripts.benchmark_ibm_phase2 import peak_rss

SEEDS = (17, 29, 41)
EPOCHS = 12
BATCH = 2048
MODELS = ("constant", "logistic", "forest", "relation-sage", "temporal-sage")


def neural(kind, array, output, seed):
    import torch
    from torch import nn

    if not torch.cuda.is_available():
        raise RuntimeError("GPU profile requires CUDA")
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.relations = nn.ModuleList([nn.Linear(2, 16), nn.Linear(2, 16)])
            self.history = nn.GRU(2, 12, batch_first=True) if kind == "temporal-sage" else None
            self.head = nn.Sequential(nn.Linear(34 + (12 if self.history else 0), 32),
                                      nn.LayerNorm(32), nn.SiLU(), nn.Linear(32, 1))

        def forward(self, local, observed, sequence):
            values = [local]
            for role, projection in enumerate(self.relations):
                validity = observed[:, role, :, 2:]
                translated = torch.nn.functional.silu(projection(observed[:, role, :, :2]))
                values.append((translated * validity).sum(dim=1) / validity.sum(dim=1).clamp_min(1))
            if self.history is not None:
                _, memory = self.history(sequence)
                values.append(memory[0])
            return self.head(torch.cat(values, dim=1))[:, 0]

    model = Classifier().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss_fn = nn.BCEWithLogitsLoss()
    checkpoint = output/"training.pt"
    history = []
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cuda", weights_only=True)
        history = saved["history"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])

    def batch(rows):
        local = torch.from_numpy(array["local"][rows]).cuda()
        observed = torch.from_numpy(array["tx_context"][array["samples"][rows]]).cuda()
        sequence = torch.from_numpy(array["history"][rows]).cuda() if kind == "temporal-sage" else None
        return model(local, observed, sequence)

    rows = array["train"]
    for epoch in range(len(history), EPOCHS):
        model.train()
        order = np.random.default_rng(seed + 100003 * epoch).permutation(rows)
        loss_total = 0.0
        for start in range(0, len(rows), BATCH):
            selected = order[start:start+BATCH]
            scores = batch(selected)
            loss = loss_fn(scores, torch.from_numpy(array["labels"][selected].astype(np.float32)).cuda())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_total += float(loss.detach()) * len(selected)
        history.append(loss_total/len(rows))
        pending = checkpoint.with_suffix(".pending")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "history": history}, pending)
        pending.replace(checkpoint)
    model.eval()
    torch.cuda.synchronize()

    def score(rows):
        with torch.inference_mode():
            return np.concatenate([batch(rows[start:start+BATCH]).cpu().numpy()
                                   for start in range(0, len(rows), BATCH)])

    return score, history, torch


def experiment(model, seed, arrays, target, manifest):
    output = target/f"{model}-{seed}"
    output.mkdir(parents=True, exist_ok=True)
    path = output/"metrics.json"
    if path.exists():
        return
    model_meta = {"model": model, "seed": seed, "fingerprint": manifest["version"],
                  "epochs": EPOCHS, "batch_size": BATCH, "protocol": manifest["wallet_protocol"]}
    config = output/"config.json"
    if config.exists():
        if json.loads(config.read_text(encoding="utf-8")) != model_meta:
            raise ValueError("Run configuration changed")
    else:
        json_write(config, model_meta)
    x, y, train, val, test = [arrays[k] for k in ("local", "labels", "train", "validation", "test")]
    started = time.perf_counter()
    history, cuda = None, None
    if model in ("relation-sage", "temporal-sage"):
        score, history, cuda = neural(model, arrays, output, seed)
    elif model == "constant":
        prior = float(y[train].mean())

        def score(rows):
            return np.full(len(rows), logit(prior), dtype=np.float64)
    else:
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)) if model == "logistic" else (
            RandomForestClassifier(n_estimators=64, max_depth=12, random_state=seed, n_jobs=3))
        estimator.fit(x[train], y[train])
        joblib.dump(estimator, output/"model.joblib")

        def score(rows):
            return logit(np.clip(estimator.predict_proba(x[rows])[:, 1].astype(np.float64), 1e-8, 1-1e-8))

    trained = time.perf_counter() - started
    observed = score(val)
    threshold = threshold_from_validation(y[val], observed)
    calibration = None
    if np.ptp(observed) > 0:
        scaler = StandardScaler().fit(observed.reshape(-1, 1))
        fit = LogisticRegression(max_iter=200).fit(scaler.transform(observed.reshape(-1, 1)), y[val])
        if fit.coef_[0, 0] > 0:
            calibration = make_pipeline(scaler, fit)
            joblib.dump(calibration, output/"calibration.joblib")

    def probability(raw):
        if calibration is not None:
            return calibration.predict_proba(raw.reshape(-1, 1))[:, 1]
        return expit(raw.astype(np.float64))

    tick = time.perf_counter()
    evaluated = score(test)
    seconds = time.perf_counter() - tick
    metric = evaluate(y[test], evaluated, threshold, probabilities=probability(evaluated),
                      curves=True, budgets=(10, 50, 100))
    if model != "constant" and seed == 17:
        cases = arrays["investigation"]
        raw = score(cases)
        probs = probability(raw)
        clipped = np.clip(probs, 1e-12, 1-1e-12)
        entropy = -(clipped*np.log(clipped) + (1-clipped)*np.log1p(-clipped))/np.log(2)
        scores = pa.table({"wallet_row": cases, "snapshot": arrays["cutoff"][cases], "risk": probs,
                           "entropy": entropy, "review": raw >= threshold})
        pq.write_table(scores, output/"investigation.parquet", compression="zstd")
    result = {"model": model, "seed": seed, "metrics": metric, "training_seconds": trained,
              "inference_seconds": seconds, "test_rows_per_second": len(test)/seconds,
              "training_loss": history, "threshold": threshold, "calibrated": calibration is not None,
              "process_peak_working_set_bytes": peak_rss(),
              "torch_peak_gpu_bytes": {"allocated": cuda.cuda.max_memory_allocated(),
                                        "reserved": cuda.cuda.max_memory_reserved()} if cuda else None}
    json_write(path, result)
    print(f"{model}/{seed}: AP={metric['ap']:.6f}, wall={trained:.2f}s", flush=True)


def run(data, out):
    manifest = json.loads((data/"manifest.json").read_text(encoding="utf-8"))
    arrays = {key: processed(data, key) for key in ("labels", "cutoff", "local", "history", "tx_context",
                                                    "samples", "train", "validation", "test", "investigation")}
    for model in MODELS:
        for seed in SEEDS[:1] if model in ("constant", "logistic", "forest") else SEEDS:
            experiment(model, seed, arrays, out, manifest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("datasets/processed/elliptic-plus-observed"))
    cli.add_argument("--output", type=Path, default=Path("results/elliptic-plus-observed"))
    args = cli.parse_args()
    with threadpool_limits(limits=3):
        run(args.data, args.output)
