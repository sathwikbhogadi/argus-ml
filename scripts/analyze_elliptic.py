"""Aggregate frozen real-world benchmark runs and estimate paired block differences."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, brier_score_loss

from argus.utils import json_write


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(paths, expected_protocol):
    cases = {}
    fingerprint = None
    for path in paths:
        summary = read(path)
        manifest = read(path.parent / "dataset_manifest.json")
        if summary["fixture"] or not summary["final"] or summary["protocol"] != expected_protocol:
            raise ValueError(f"{path}: expected a final real {expected_protocol} benchmark")
        if summary["failed"]:
            raise ValueError(f"{path}: benchmark contains failed runs")
        if fingerprint is not None and manifest["version"] != fingerprint:
            raise ValueError("Benchmark dataset fingerprints differ")
        fingerprint = manifest["version"]
        for name, case in summary["models"].items():
            if name in cases:
                raise ValueError(f"Duplicate benchmark case {name}")
            cases[name] = case
    return cases, fingerprint


def weighted_ap(scores, labels, weights):
    """Exact AP with observation weights and tied-score groups."""
    order = np.argsort(-scores, kind="stable")
    return grouped_ap(scores[order], labels[order], weights[order])


def grouped_ap(sorted_scores, labels, weights):
    boundaries = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    positives = labels * weights
    cumulative_positive = np.cumsum(positives)[boundaries]
    cumulative_weight = np.cumsum(weights)[boundaries]
    precision = np.divide(
        cumulative_positive, cumulative_weight, out=np.zeros_like(cumulative_positive, dtype=float),
        where=cumulative_weight > 0,
    )
    return float(np.sum(np.diff(np.r_[0, cumulative_positive]) * precision) / cumulative_positive[-1])


def load_scores(root, case):
    by_seed = {}
    for trial in case["runs"]:
        path = root / trial["run_id"] / "predictions.parquet"
        table = pq.read_table(path, filters=[("split", "=", "test")])
        row = {name: table[name].to_numpy() for name in
               ("tx_id", "step", "label", "score", "probability", "uncertainty")
               if name in table.column_names}
        by_seed[trial["seed"]] = row
    return by_seed


def prepare(row):
    order = np.argsort(-row["score"], kind="stable")
    return (row["score"][order], row["label"][order], (row["step"][order] - 35) // 3)


def paired(left, right, draws):
    if left.keys() != right.keys():
        raise ValueError("Paired comparison requires the same seeds")
    items = []
    points = []
    for seed, a in left.items():
        b = right[seed]
        if not all(np.array_equal(a[key], b[key]) for key in ("tx_id", "step", "label")):
            raise ValueError("Paired comparison populations differ")
        a, b = prepare(a), prepare(b)
        items.append((a, b))
        points.append(grouped_ap(b[0], b[1], np.ones(len(b[0])))
                      - grouped_ap(a[0], a[1], np.ones(len(a[0]))))
    differences = [
        np.mean([grouped_ap(b[0], b[1], weights[b[2]]) - grouped_ap(a[0], a[1], weights[a[2]])
                 for a, b in items])
        for weights in draws
    ]
    return {"mean_ap_difference": float(np.mean(points)),
            "interval_95": np.quantile(differences, [0.025, 0.975]).tolist()}


def ranked_budget(row, budget):
    risk, entropy = row["probability"], row["uncertainty"]
    risk_order = np.lexsort((row["tx_id"], -risk))
    entropy_order = np.lexsort((row["tx_id"], -entropy))
    uncertain_n = budget // 5
    chosen = risk_order[:budget - uncertain_n]
    reserve = entropy_order[~np.isin(entropy_order, chosen)][:uncertain_n]
    labels = row["label"]
    return {
        name: {"precision": float(labels[order].mean()),
               "recall": float(labels[order].sum() / labels.sum())}
        for name, order in {
            "probability": risk_order[:budget], "entropy": entropy_order[:budget],
            "probability_with_entropy_reserve": np.r_[chosen, reserve],
        }.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prospective", type=Path, nargs="+", required=True)
    parser.add_argument("--retrospective", type=Path, nargs="+", default=[])
    parser.add_argument("--ablation", type=Path, required=True)
    parser.add_argument("--adaptation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models, version = collect(args.prospective, "prospective")
    variants, variant_version = collect([args.ablation], "prospective")
    if variant_version != version or read(args.adaptation.parent / "dataset_manifest.json")["version"] != version:
        raise ValueError("Analysis datasets differ")
    retrospective, retrospective_version = collect(args.retrospective, "benchmark")
    if retrospective and retrospective_version != version:
        raise ValueError("Retrospective dataset differs from prospective dataset")
    root = args.prospective[0].parent.parent
    from_run = {name: load_scores(root, case) for name, case in (models | variants).items()}
    comparisons = {
        "A1_topology": ("logistic", "gcn"),
        "A2_temporal": ("gcn", "temporal"),
        "A3_anomaly_branch": ("fusion", "fusion_anomaly"),
        "A4_weighted": ("gcn_unweighted", "gcn"),
        "A5_focal": ("gcn", "gcn_focal"),
        "A10_incoming_cap": ("gcn", "gcn_capped_8"),
        "A11_gcn_log_degree": ("gcn", "gcn_degree"),
        "A11_logistic_log_degree": ("logistic", "logistic_degree"),
    }
    rng = np.random.default_rng(20261222)
    draws = rng.multinomial(5, np.full(5, 0.2), size=750)
    analysis = {
        name: {"reference": a, "variant": b, **paired(from_run[a], from_run[b], draws)}
        for name, (a, b) in comparisons.items()
    }
    calibration = []
    for trial in models["gcn"]["runs"]:
        metrics = read(root / trial["run_id"] / "metrics.json")
        calibration.append({
            "seed": trial["seed"], "risk_brier": metrics["test"]["brier"],
            "raw_brier": metrics["uncalibrated"]["test"]["brier"],
            "risk_ece": metrics["test"]["ece"], "raw_ece": metrics["uncalibrated"]["test"]["ece"],
        })
    analysis["A6_calibration"] = calibration
    adaptation = read(args.adaptation)
    for key, a, b in (
        ("A7_periodic", "frozen", "periodic"), ("A8_drift", "periodic_history", "drift"),
        ("A9_replay", "periodic", "replay"),
    ):
        analysis[key] = {"reference": a, "variant": b,
                         "reference_ap": adaptation[a]["metrics"]["ap"],
                         "variant_ap": adaptation[b]["metrics"]["ap"]}
    ranking = from_run["gcn"][17]
    analysis["A12_ranking"] = {str(count): ranked_budget(ranking, count)
                               for count in (100, 500, 1000)}
    members = list(from_run["gcn"].values())
    if any(not np.array_equal(member["tx_id"], ranking["tx_id"]) for member in members):
        raise ValueError("Ensemble evaluation populations differ")
    probabilities = np.stack([member["probability"] for member in members])
    ensemble = probabilities.mean(axis=0)
    disagreement = probabilities.std(axis=0)
    analysis["ensemble_uncertainty"] = {
        "members": len(members),
        "mean_member_probability_ap": float(average_precision_score(ranking["label"], ensemble)),
        "mean_member_probability_brier": float(brier_score_loss(ranking["label"], ensemble)),
        "mean_prediction_standard_deviation": float(disagreement.mean()),
        "p95_prediction_standard_deviation": float(np.quantile(disagreement, 0.95)),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    json_write(args.output / "summary.json", {
        "fixture": False, "protocol": "prospective", "final": True,
        "dataset_fingerprint": version, "models": models | variants, "failed": [],
    })
    if retrospective:
        json_write(args.output / "retrospective.json", {
            "fixture": False, "protocol": "benchmark", "final": True,
            "dataset_fingerprint": version, "models": retrospective, "failed": [],
        })
    json_write(args.output / "ablations.json", {
        "dataset_fingerprint": version, "block_size_snapshots": 3, "bootstrap_draws": 750,
        "gcn_investigation_seed": 17, "analysis": analysis,
        "input_summaries": [str(path) for path in [*args.prospective, *args.retrospective,
                                                    args.ablation, args.adaptation]],
    })


if __name__ == "__main__":
    main()
