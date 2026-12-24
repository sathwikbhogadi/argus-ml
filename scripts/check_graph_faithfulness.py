"""Check joint deletion sensitivity of selected real-data graph explanations."""

import argparse
from pathlib import Path

import numpy as np
import torch

from argus.inference import Run
from argus.utils import json_write


@torch.inference_mode()
def measure(run, seed: int = 17):
    def predict_without(graph, history, local, indices):
        modified = graph.clone()
        keep = torch.ones(graph.num_edges, dtype=torch.bool)
        keep[np.asarray(indices)] = False
        modified.edge_index = graph.edge_index[:, keep]
        return float(run.model(modified, history)[local].sigmoid())

    rows = []
    rng = np.random.default_rng(seed)
    for step in range(31, 35):
        snapshot, graph, history = run._graph_context(step)
        edges = graph.edge_index.numpy()
        incident_count = np.bincount(edges.ravel(), minlength=len(snapshot.rows))
        eligible = np.flatnonzero(incident_count >= 4)
        selected = rng.choice(eligible, size=min(4, len(eligible)), replace=False)
        original = run.model(graph, history).sigmoid().numpy()
        for local in selected:
            shortlist = np.flatnonzero(np.any(edges == local, axis=0))[:16]

            before = float(original[local])
            magnitudes = [
                abs(before - predict_without(graph, history, local, [index])) for index in shortlist
            ]
            strongest = shortlist[np.argsort(-np.asarray(magnitudes), kind="stable")[:2]]
            controls = []
            others = shortlist[~np.isin(shortlist, strongest)]
            for _ in range(5):
                chosen = rng.choice(others, size=2, replace=False)
                controls.append(abs(before - predict_without(graph, history, local, chosen)))
            rows.append({
                "step": step, "incident_edges_considered": len(shortlist),
                "selected_joint_delta": abs(before - predict_without(graph, history, local, strongest)),
                "random_joint_delta_mean": float(np.mean(controls)),
            })
    if not rows:
        raise ValueError("No validation nodes with four observed incident edges")
    return {
        "model": run.version, "fixture": run.config.fixture, "seed": seed,
        "validation_windows": [31, 34], "nodes_tested": len(rows),
        "mean_selected_joint_delta": float(np.mean([row["selected_joint_delta"] for row in rows])),
        "mean_random_joint_delta": float(np.mean([row["random_joint_delta_mean"] for row in rows])),
        "compared_edges_per_deletion": 2, "rows": rows,
        "limitations": "Model sensitivity under edge deletion in selected validation snapshots. "
                       "Random controls draw from the other incident edges in the same shortlist.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run = Run(args.run)
    if run.spec.family != "graph" or run.config.protocol != "prospective":
        parser.error("Supply a prospective graph checkpoint with validation snapshots")
    json_write(args.output, measure(run))


if __name__ == "__main__":
    main()
