"""Static graph benchmarks with fixed stratified splits and bounded seeded sampling."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from argus.data.adapters.t_graph import load, sample
from argus.evaluation import evaluate, threshold_from_validation
from argus.utils import json_write
from scripts.benchmark_ibm_phase2 import neural, peak_rss

BATCH_SIZE = 256
EPOCHS = 12
MODELS = ("constant", "logistic", "forest", "isolation", "xgboost", "mlp", "autoencoder", "gcn", "sage", "gat")


def splits(labels):
    all_rows = np.arange(len(labels), dtype=np.int32)
    train, remaining = train_test_split(all_rows, test_size=0.4, random_state=17,
                                        stratify=labels)
    validation, test = train_test_split(remaining, test_size=0.5, random_state=18,
                                            stratify=labels[remaining])
    return tuple(np.sort(rows) for rows in (train, validation, test))


def fit_net(model_name, graph, x, train, seed, fanout, output, *, batch_size, epochs):
    import torch
    from torch import nn
    from torch_geometric.nn import GATConv, GCNConv, SAGEConv

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    y = graph.labels
    methods = {"gcn": GCNConv, "sage": SAGEConv, "gat": GATConv}

    class NodeClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = methods[model_name](x.shape[1], 32) if model_name in methods else None
            self.local = nn.Linear(x.shape[1], 32)
            self.head = nn.Sequential(nn.LayerNorm(32), nn.SiLU(), nn.Linear(32, 1))

        def forward(self, features, edges, count):
            expected = self.local(features[:count])
            if self.conv is not None:
                expected = expected + self.conv(features, edges)[:count]
            return self.head(expected)[:, 0]

    model = NodeClassifier().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    criterion = nn.BCEWithLogitsLoss()
    gpu = torch.device("cuda")

    def forward(seed_rows, rng):
        if model_name not in methods:
            return model(torch.as_tensor(x[seed_rows], device=gpu), None, len(seed_rows))
        neighbors, target = sample(graph, seed_rows, fanout, rng)
        other = len(seed_rows) + np.arange(len(neighbors), dtype=np.int64)
        edges = np.stack((other, target))
        # The GCN uses the symmetric sampled-star operator. Other models aggregate
        # outbound neighbors into the seed using the reversed message direction.
        if model_name == "gcn":
            edges = np.concatenate((edges, edges[::-1]), axis=1)
        features = torch.as_tensor(x[np.concatenate((seed_rows, neighbors))], device=gpu)
        return model(features, torch.as_tensor(edges, device=gpu), len(seed_rows))

    checkpoint = output / "training.pt"
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=gpu, weights_only=True)
        history = state["history"]
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    for epoch in range(len(history), epochs):
        model.train()
        rng = np.random.default_rng(seed + 100003 * epoch)
        shuffled = rng.permutation(train)
        running = 0.0
        for start in range(0, len(train), batch_size):
            rows = shuffled[start:start + batch_size]
            score = forward(rows, rng)
            loss = criterion(score, torch.as_tensor(y[rows].astype(np.float32), device=gpu))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach()) * len(rows)
        history.append(running/len(train))
        pending = checkpoint.with_suffix(".pending")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "history": history}, pending)
        pending.replace(checkpoint)
        print(f"{model_name}/{seed} epoch {epoch+1}/{epochs}: {history[-1]:.6f}", flush=True)
    model.eval()
    torch.cuda.synchronize()

    def predict(rows):
        rng = np.random.default_rng(913)
        with torch.inference_mode():
            return np.concatenate([
                forward(rows[start:start+batch_size], rng).sigmoid().cpu().numpy()
                for start in range(0, len(rows), batch_size)])

    return predict, history, torch


def run(dataset, models, seeds, fanout, target):
    import joblib

    graph, manifest = load(Path("datasets/raw")/dataset/dataset, dataset)
    if dataset == "tsocial" and any(model not in {"constant", "logistic", "sage"} for model in models):
        raise ValueError("The bounded T-Social profile supports constant, logistic and GraphSAGE")
    batch_size, epochs = (2048, 2) if dataset == "tsocial" else (BATCH_SIZE, EPOCHS)
    y = graph.labels
    train, val, test = splits(y)
    if dataset == "tfinance":
        scaler = StandardScaler().fit(graph.features[train])
        x = scaler.transform(graph.features).astype(np.float32)
    else:
        x = np.asarray(graph.features, dtype=np.float32)
        scaler = StandardScaler().fit(x[train])
        x = scaler.transform(x, copy=False)
    for model in models:
        for seed in seeds[:1] if model in {"constant", "logistic"} else seeds:
            graph_model = model in {"gcn", "sage", "gat"}
            output = target / (f"{model}-{seed}-{fanout}" if graph_model else f"{model}-{seed}")
            output.mkdir(parents=True, exist_ok=True)
            result = output / "metrics.json"
            if result.exists():
                continue
            config = {"dataset_sha256": manifest["sha256"], "model": model, "seed": seed,
                      "epochs": epochs, "fanout": fanout if graph_model else None}
            config_file = output / "config.json"
            if config_file.exists() and json.loads(config_file.read_text(encoding="utf-8")) != config:
                raise ValueError("Cannot resume a different static graph experiment")
            json_write(config_file, config)
            started = time.perf_counter()
            history = None
            cuda = None
            if model == "autoencoder":
                options = {"neural_epochs": EPOCHS, "neural_batch_size": BATCH_SIZE}
                score, _, history, cuda = neural(model, options, output,
                                                 graph.features.astype(np.float32), y, train, seed)
            elif model in {"mlp", "gcn", "sage", "gat"}:
                score, history, cuda = fit_net(model, graph, x, train, seed, fanout, output,
                                                    batch_size=batch_size, epochs=epochs)
            elif model == "constant":
                prior = y[train].mean()

                def score(rows, prior=prior):
                    return np.full(len(rows), prior)
            else:
                if model == "xgboost":
                    from xgboost import XGBClassifier

                    estimator = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.15,
                                              tree_method="hist", device="cuda", n_jobs=3,
                                              random_state=seed)
                else:
                    estimator = {
                        "logistic": LogisticRegression(max_iter=200),
                        "forest": RandomForestClassifier(n_estimators=50, max_depth=12,
                                                         n_jobs=3, random_state=seed),
                        "isolation": IsolationForest(n_estimators=100, n_jobs=3, random_state=seed),
                    }[model]
                with threadpool_limits(limits=3):
                    if model == "isolation":
                        estimator.fit(x[train])
                    else:
                        estimator.fit(x[train], y[train])
                if model == "xgboost":
                    raw = json.loads(estimator.get_booster().save_config())
                    if not raw["learner"]["generic_param"]["device"].startswith("cuda"):
                        raise RuntimeError("XGBoost did not train on CUDA")

                def score(rows, estimator=estimator, model_name=model):
                    if model_name == "isolation":
                        return -estimator.score_samples(x[rows])
                    return estimator.predict_proba(x[rows])[:, 1]

                joblib.dump(estimator, output / "model.joblib")
            elapsed = time.perf_counter() - started
            validation_score = score(val)
            threshold = threshold_from_validation(y[val], validation_score)
            started = time.perf_counter()
            scores = score(test)
            latency = time.perf_counter() - started
            metric = evaluate(y[test], scores, threshold, probabilities=None if model in {"isolation", "autoencoder"}
                              else scores, budgets=(10, 50, 100, 1000), curves=True)
            if model != "autoencoder":
                joblib.dump(scaler, output / "scaler.joblib")
            pq.write_table(pa.table({"node": test, "label": y[test], "score": scores}),
                           output / "predictions.parquet", compression="zstd")
            gpu = None if cuda is None else {
                "allocated": cuda.cuda.max_memory_allocated(), "reserved": cuda.cuda.max_memory_reserved(),
                "name": cuda.cuda.get_device_name(),
            }
            value = {"model": model, "seed": seed, "fanout": config["fanout"], "threshold": threshold,
                     "partitions": {part: {"rows": len(rows), "positives": int(y[rows].sum())}
                                    for part, rows in zip(("train", "validation", "test"), (train, val, test))},
                     "metrics": metric, "batch_size": batch_size, "epochs": epochs, "training_seconds": elapsed, "inference_seconds": latency,
                     "test_rows_per_second": len(test) / latency, "training_loss": history,
                     "torch_peak_gpu_bytes": gpu, "process_peak_working_set_bytes": peak_rss()}
            json_write(result, value)
            print(f"{output.name}: AP {metric['ap']:.6f}, training {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41])
    parser.add_argument("--fanout", type=int, choices=[5, 15], default=15)
    parser.add_argument("--dataset", choices=["tfinance", "tsocial"], default="tfinance")
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    target = args.target or Path("results") / f"{args.dataset}-phase2"
    run(args.dataset, args.models, args.seeds, args.fanout, target)
