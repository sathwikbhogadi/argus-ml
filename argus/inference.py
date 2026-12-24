"""Inference over a locally configured, integrity-checked research run."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pyarrow.parquet as pq
from sklearn.preprocessing import StandardScaler

from argus.calibration import Platt, entropy
from argus.config import HARDWARE, Experiment
from argus.data.adapters.elliptic import load
from argus.graph import snapshots
from argus.models import MODELS
from argus.utils import digest, now, sha256


def document(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Prediction:
    prediction_id: str
    transaction_id: str
    task: str
    risk_score: float
    score_type: str
    calibrated_probability: float | None
    uncertainty: float | None
    model_version: str
    predicted_at: str
    observation_step: int
    explanation_ref: str
    review_recommendation: str
    fixture: bool


class Run:
    def __init__(self, directory: Path, *, trust_local_pickle: bool = False):
        self.directory = directory
        self.meta = document(directory / "model_metadata.json")
        self.version = self.meta["run_id"]
        if self.version != directory.name:
            raise ValueError("Run directory and model version disagree")
        raw_config = document(directory / "config.json")
        if digest(raw_config) != self.meta["config_id"]:
            raise ValueError("Run config fingerprint differs from model metadata")
        self.config = Experiment(**{key: value for key, value in raw_config.items() if key != "final"})
        self.spec = MODELS[self.config.model]
        checkpoint_name = ("model.joblib" if self.spec.family in {"classical", "anomaly"}
                           else "weights.pt")
        checkpoint = directory / checkpoint_name
        if sha256(checkpoint) != self.meta["checkpoint_sha256"]:
            raise ValueError("Checkpoint hash verification failed")
        for name, expected in self.meta["auxiliary_sha256"].items():
            if name not in {"scaler.json", "anomaly_reference.npy"} or sha256(directory / name) != expected:
                raise ValueError("Auxiliary artifact integrity check failed")
        self.data = load(Path(self.config.raw), fixture=self.config.fixture,
                         provider_version=self.config.provider_version)
        if self.data.manifest["version"] != document(directory / "dataset_manifest.json")["version"]:
            raise ValueError("Configured data differ from the run's data fingerprint")
        self.x, self.features = self.data.inputs(self.config.protocol, self.config.feature_view)
        self.platt = Platt(**self.meta["calibrator"]) if self.meta["calibrator"] else None
        self.threshold = float(self.meta["threshold"])
        self.cutoff = int(self.meta["data_cutoff"])
        self.snapshot_index = {s.step: s for s in snapshots(self.data, cutoff=self.cutoff)}
        self.adjacency = []
        graph_edges = self.data.edges
        for edges in (graph_edges, graph_edges[::-1]):
            ordered = edges[:, np.argsort(edges[0], kind="stable")]
            self.adjacency.append(ordered)
        if self.spec.family in {"classical", "anomaly"}:
            if not trust_local_pickle:
                raise ValueError("Joblib requires explicit trust in this locally generated run")
            self.model = joblib.load(checkpoint)
        else:
            self.model = self._load_torch(checkpoint)
        recorded = pq.read_table(directory / "predictions.parquet", columns=["tx_id", "step", "score"])
        self.recorded = list(zip(*(column.to_pylist() for column in recorded.columns)))
        self.scored = len(self.recorded)
        self.flags = sorted(
            [(tx, step, value) for tx, step, value in self.recorded
             if step > (30 if self.config.protocol == "prospective" else 34) and value >= self.threshold],
            key=lambda row: (-row[2], row[0]),
        )
        steps = recorded["step"].to_numpy()
        counts = np.bincount(steps, minlength=self.cutoff + 1)
        score_sums = np.bincount(steps, weights=recorded["score"].to_numpy(), minlength=self.cutoff + 1)
        flagged = np.bincount(np.array([step for _, step, _ in self.flags], dtype=np.int64),
                              minlength=self.cutoff + 1)
        self.activity = [
            {"step": step, "analyzed": int(counts[step]), "flagged": int(flagged[step]),
             "mean_score": float(score_sums[step] / counts[step])}
            for step in range(1, self.cutoff + 1) if counts[step]
        ]

    def _load_torch(self, checkpoint: Path):
        import torch
        from torch import nn

        stats = document(self.directory / "scaler.json")
        self.scaler = StandardScaler()
        self.scaler.mean_ = np.asarray(stats["mean"])
        self.scaler.scale_ = np.asarray(stats["scale"])
        self.scaler.n_features_in_ = len(self.scaler.mean_)
        width = self.x.shape[1]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if self.spec.family == "graph":
            from argus.models.graph_models import SnapshotNetwork

            network = SnapshotNetwork(self.config.model, width, HARDWARE[self.config.profile].hidden,
                                      self.config.graph_backend, self.config.anomaly_branch,
                                      self.config.temporal_interaction)
            network.load_state_dict(state)
            return network.eval()
        from argus.models.autoencoder import Reconstruction

        hidden = max(2, min(32, width // 2))
        network = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, width))
        network.load_state_dict(state)
        reference = np.load(self.directory / "anomaly_reference.npy", allow_pickle=False)
        return Reconstruction(network.eval(), self.scaler, reference)

    def row(self, transaction_id: int) -> int:
        if not 0 <= transaction_id <= np.iinfo(np.int64).max:
            raise KeyError("Transaction identifier is outside the supported range")
        index = int(np.searchsorted(self.data.ids, transaction_id))
        if (
            index >= len(self.data.ids) or self.data.ids[index] != transaction_id
            or self.data.steps[index] > self.cutoff
        ):
            raise KeyError("Transaction unavailable at the run observation cutoff")
        return index

    def _graph_context(self, step: int):
        import torch

        from argus.models.graph_models import graph_input

        history_count = HARDWARE[self.config.profile].history
        keys = [key for key in self.snapshot_index if key < step][-history_count:]
        if self.config.model not in {"fusion", "temporal"}:
            keys = []
        snapshot = self.snapshot_index[step]

        def graph(item):
            graph = graph_input(item, self.x, self.config, torch.device("cpu"))
            graph.x = graph.x.new_tensor(self.scaler.transform(graph.x.numpy()))
            return graph

        return snapshot, graph(snapshot), [graph(self.snapshot_index[key]) for key in keys]

    def raw_scores(self, rows: np.ndarray) -> np.ndarray:
        if self.spec.family != "graph":
            return self.model.score(self.x[rows])
        import torch

        values = np.empty(len(rows), dtype=np.float64)
        with torch.inference_mode():
            for step in np.unique(self.data.steps[rows]):
                take = self.data.steps[rows] == step
                snapshot, graph, history = self._graph_context(int(step))
                local = np.searchsorted(snapshot.rows, rows[take])
                values[take] = self.model(graph, history)[local].sigmoid().numpy()
        return values

    def prediction_id(self, transaction_id: int) -> str:
        return digest([self.version, transaction_id])[:32]

    def predict(self, identifiers: list[int]) -> list[dict]:
        rows = np.array([self.row(identifier) for identifier in identifiers], dtype=np.int64)
        scores = self.raw_scores(rows)
        probabilities = self.platt.predict(scores) if self.platt else None
        uncertainties = entropy(probabilities) if probabilities is not None else None
        when = now()
        reports = []
        for i, (identifier, row) in enumerate(zip(identifiers, rows)):
            probability = float(probabilities[i]) if probabilities is not None else None
            risk = probability if probability is not None else float(scores[i])
            reports.append(asdict(Prediction(
                self.prediction_id(identifier), str(identifier), "transaction",
                risk, self.meta["score_type"], probability,
                float(uncertainties[i]) if uncertainties is not None else None,
                self.version, when, int(self.data.steps[row]), f"/explanations/{identifier}",
                "prioritized review" if risk >= self.threshold else "routine review",
                self.config.fixture,
            )))
        return reports

    def explain(self, transaction_id: int) -> dict:
        row = self.row(transaction_id)
        if self.spec.family == "graph":
            return self._explain_graph(row)
        vector = self.x[row]
        reference = self.model.scaler.mean_
        perturbed = np.broadcast_to(vector, (len(vector), len(vector))).copy()
        np.fill_diagonal(perturbed, reference)
        original = self.model.score(vector.reshape(1, -1))[0]
        scores = self.model.score(perturbed)
        if self.platt:
            original, scores = self.platt.predict(np.asarray([original]))[0], self.platt.predict(scores)
        delta = original - scores
        best = np.argsort(-np.abs(delta), kind="stable")[:8]
        return {
            "method": "training-mean replacement", "original_score": float(original),
            "features": [{"name": self.features[index], "score_change": float(delta[index])}
                         for index in best],
            "edges": [], "limitation": "Single-feature sensitivity. Perturbations can be out of distribution.",
        }

    def _explain_graph(self, row: int) -> dict:
        import torch

        snapshot, graph, history = self._graph_context(int(self.data.steps[row]))
        local = int(np.searchsorted(snapshot.rows, row))
        observed_edges = graph.edge_index.numpy()
        candidates = np.flatnonzero(np.any(observed_edges == local, axis=0))[:16]
        changes = []
        with torch.inference_mode():
            original = float(self.model(graph, history)[local].sigmoid())
            if self.platt:
                original = float(self.platt.predict(np.array([original]))[0])
            for index in candidates:
                modified = graph.clone()
                mask = torch.arange(graph.num_edges) != int(index)
                modified.edge_index = graph.edge_index[:, mask]
                score = float(self.model(modified, history)[local].sigmoid())
                if self.platt:
                    score = float(self.platt.predict(np.array([score]))[0])
                source, target = self.data.ids[snapshot.rows[observed_edges[:, index]]]
                changes.append({"source": str(source), "target": str(target), "score_change": original - score})
        return {"method": "incident-edge deletion", "original_score": original, "features": [],
                "edges": sorted(changes, key=lambda item: -abs(item["score_change"]))[:8],
                "limitation": "Up to sixteen incident edges probed individually with past context fixed."}

    def neighborhood(self, transaction_id: int, limit: int, first: int, last: int) -> dict:
        index = self.row(transaction_id)
        step = int(self.data.steps[index])
        if not first <= step <= last:
            return {"nodes": [], "edges": [], "truncated": False}
        relationships = set()
        truncated = False
        for reverse, edges in enumerate(self.adjacency):
            positions = np.searchsorted(edges[0], [index, index + 1])
            lo, hi = map(int, positions)
            if hi - lo > limit:
                truncated = True
            for neighbor in edges[1, lo:min(hi, lo + limit)]:
                source, target = (int(neighbor), index) if reverse else (index, int(neighbor))
                relationships.add((source, target))
        ordered = sorted(relationships)
        truncated = truncated or len(ordered) > limit
        ordered = ordered[:limit]
        selected = sorted({index, *(i for edge in ordered for i in edge)})
        ids = [int(self.data.ids[i]) for i in selected]
        predictions = self.predict(ids)
        return {
            "nodes": [{"id": item["transaction_id"], "step": item["observation_step"],
                       "risk": item["risk_score"]} for item in predictions],
            "edges": [{"source": str(self.data.ids[i]), "target": str(self.data.ids[j]),
                       "relation": "payment flow"} for i, j in ordered],
            "truncated": truncated,
        }
