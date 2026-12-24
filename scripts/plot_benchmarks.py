"""Plot matched benchmark summaries and their across-seed AP variability."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summaries", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models, means, errors = [], [], []
    fixture = []
    for path in args.summaries:
        summary = json.loads(path.read_text(encoding="utf-8"))
        fixture.append(summary["fixture"])
        for name, value in summary["models"].items():
            measured = value["summary"]["ap"]
            if measured["mean"] is not None:
                models.append(name.replace("_", " "))
                means.append(measured["mean"])
                errors.append(measured["std"] or 0)
    if not means or len(set(fixture)) > 1:
        parser.error("Supply completed summaries from a single provenance group")
    figure, axis = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    axis.barh(models, means, xerr=errors, capsize=3, color="#197f75")
    axis.invert_yaxis()
    axis.set_xlim(0, 1.01)
    axis.set_xlabel("Mean average precision ± sample standard deviation across seeds")
    axis.set_title("ARGUS fixture workflow verification" if fixture[0] else "ARGUS benchmark")
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
