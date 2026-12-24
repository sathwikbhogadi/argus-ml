"""Aggregate Phase 2 run artifacts and render local benchmark figures."""
import argparse
import csv
import html
import json
from pathlib import Path
from statistics import mean, stdev

COLORS = ("#124959", "#305bc2", "#a0552a", "#08785a", "#ae2d69", "#67469b", "#314039", "#f18a3a")


def plot(path, title, xlabel, ylabel, series):
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="550" viewBox="0 0 800 550">',
                '<rect width="800" height="550" fill="white"/>',
                f'<text x="40" y="33" font-size="20">{html.escape(title)}</text>']
    for i in range(6):
        h = 451 - i*78
        w = 69 + i*94
        elements += [f'<path d="M69 {h} H539 M{w} 61 V451" stroke="#dce3e9"/>',
                     f'<text x="35" y="{h+4}">{i/5:.1f}</text>',
                     f'<text x="{w-10}" y="473">{i/5:.1f}</text>']
    elements += [f'<text x="270" y="508">{html.escape(xlabel)}</text>',
                 f'<text transform="translate(18 320) rotate(-90)">{html.escape(ylabel)}</text>']
    for i, (label, coordinates) in enumerate(series.items()):
        if not coordinates:
            continue
        color = COLORS[i % len(COLORS)]
        points = " ".join(f"{69 + p[0]*470:.2f},{451 - p[1]*390:.2f}" for p in coordinates)
        elements.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        if len(coordinates) == 1:
            x, y = points.split(",")
            elements.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>')
        elements.append(f'<text x="560" y="{85+i*29}" fill="{color}">{html.escape(label)}</text>')
    path.write_text("\n".join(elements + ["</svg>"]), encoding="utf-8")


def summarize(directory):
    groups = {}
    for path in sorted(directory.glob("*/metrics.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        run["artifact"] = path.as_posix()
        key = run["model"] + (f" (fanout {run['fanout']})" if run.get("fanout") else "")
        groups.setdefault(key, []).append(run)
    results = []
    for model, runs in groups.items():
        values = [run["metrics"]["ap"] for run in runs]
        result = {"model": model, "runs": len(runs), "ap_mean": mean(values),
                  "ap_sd": stdev(values) if len(values) > 1 else None,
                  "prevalence": runs[0]["metrics"]["prevalence"],
                  "seeds": [run["seed"] for run in runs], "artifacts": [run["artifact"] for run in runs]}
        for metric in ("roc_auc", "f1", "precision", "recall", "fpr", "mcc", "brier", "ece"):
            values = [run["metrics"][metric] for run in runs if run["metrics"].get(metric) is not None]
            result[metric] = mean(values) if values else None
        result["train_seconds_mean"] = mean(run["training_seconds"] for run in runs)
        result["inference_rows_per_second_mean"] = mean(run["test_rows_per_second"] for run in runs)
        results.append(result)
    return sorted(results, key=lambda item: item["ap_mean"], reverse=True), groups


def main(root, target):
    if target.exists():
        raise FileExistsError(target)
    target.mkdir(parents=True)
    output = {}
    for dataset in ("ibm-hi-small-phase2", "tfinance-phase2", "tsocial-phase2", "elliptic-plus-observed"):
        models, groups = summarize(root / dataset)
        output[dataset] = models
        if not models:
            continue
        chosen = {item["model"]: groups[item["model"]][0]["metrics"] for item in models[:5]}
        chosen["constant"] = groups["constant"][0]["metrics"]
        for key, x, y in (("pr", "Recall", "Precision"), ("roc", "False positive rate", "True positive rate")):
            plot(target / f"{dataset}-{key}.svg", f"{dataset} {key.upper()} (first seed per model)", x, y,
                 {model: [(p["x"], p["y"]) for p in results["curves"][key]]
                  for model, results in chosen.items()})
        plot(target / f"{dataset}-calibration.svg", f"{dataset} reliability (first seed per model)",
             "Mean estimate", "Observed frequency",
             {"Ideal": [(0, 0), (1, 1)], **{
                 model: [(p["confidence"], p["frequency"]) for p in results["reliability"]]
                 for model, results in chosen.items() if "reliability" in results}})
        columns = ("model", "runs", "ap_mean", "ap_sd", "prevalence", "roc_auc", "f1", "precision",
                   "recall", "fpr", "mcc", "brier", "ece", "train_seconds_mean", "inference_rows_per_second_mean")
        with (target / f"{dataset}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(models)
        with (target / f"{dataset}-confusion.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["model", "seed", "true_negatives", "false_positives", "false_negatives", "true_positives"])
            for model, runs in groups.items():
                for run in runs:
                    matrix = run["metrics"]["confusion_matrix"]
                    writer.writerow([model, run["seed"], *matrix[0], *matrix[1]])
    continual = root / "ibm-hi-small-phase2" / "continual.json"
    if continual.exists():
        report = json.loads(continual.read_text(encoding="utf-8"))
        scale = max(len(report["windows"])-1, 1)
        plot(target / "ibm-continual-ap.svg", "IBM delayed-label replay (window AP)", "Fraction of replay windows", "AP",
             {policy: [(window["index"]/scale, point) for window in report["windows"]
                       if (point := window["policies"][policy]["metrics_after_label_reveal"]["ap"]) is not None]
              for policy in report["policies"]})
    (target / "summary.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print({k: len(v) for k, v in output.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--target", type=Path, default=Path("results/phase2-report"))
    args = parser.parse_args()
    main(args.root, args.target)
