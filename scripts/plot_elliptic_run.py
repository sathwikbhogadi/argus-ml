"""Produce real-data discrimination and calibration figures from a frozen run."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def line(axis, points, xlabel, ylabel, title):
    axis.plot([p["x"] for p in points], [p["y"] for p in points], color="#197f75")
    axis.set(xlabel=xlabel, ylabel=ylabel, title=title, xlim=(0, 1), ylim=(0, 1))
    axis.grid(alpha=0.25)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads((args.run / "metrics.json").read_text(encoding="utf-8"))
    metadata = json.loads((args.run / "model_metadata.json").read_text(encoding="utf-8"))
    test = metrics["test"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    fig.suptitle(f"Elliptic {metadata['protocol']} · {metadata['model']} · snapshots 35–49")
    line(axes[0, 0], test["curves"]["pr"], "Recall", "Precision", "Precision–recall")
    axes[0, 0].axhline(test["prevalence"], color="#5e6570", linestyle=":")
    line(axes[0, 1], test["curves"]["roc"], "False positive rate", "True positive rate", "ROC")
    reliability = axes[1, 0]
    for label, rows in (("Platt", test["reliability"]),
                        ("Raw", metrics["uncalibrated"]["test"]["reliability"])):
        reliability.plot([row["confidence"] for row in rows], [row["frequency"] for row in rows],
                         marker="o", label=label)
    reliability.plot([0, 1], [0, 1], color="#5e6570", linestyle=":")
    reliability.set(xlabel="Mean model probability", ylabel="Observed illicit fraction",
                    title="Reliability", xlim=(0, 1), ylim=(0, 1))
    reliability.legend()
    windows = sorted((int(step), value["ap"]) for step, value in metrics["by_snapshot"].items())
    axes[1, 1].plot([row[0] for row in windows], [row[1] for row in windows], marker="o", color="#197f75")
    axes[1, 1].set(xlabel="Snapshot", ylabel="Average precision", title="Performance by snapshot",
                   ylim=(0, 1))
    axes[1, 1].grid(alpha=0.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
