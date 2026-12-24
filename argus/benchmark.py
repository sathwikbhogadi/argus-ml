"""Run matched configuration/seed comparisons and aggregate realized metrics."""

import logging
import tomllib
from dataclasses import replace
from pathlib import Path
from statistics import fmean, stdev
from uuid import uuid4

from argus.config import Experiment
from argus.data.adapters.elliptic import load
from argus.holdout import require_open_holdout
from argus.inference import document
from argus.training import train
from argus.utils import json_write, sha256

LOGGER = logging.getLogger(__name__)


def benchmark(path: Path, *, final: bool = False) -> Path:
    with path.open("rb") as source:
        values = tomllib.load(source)
    base = Experiment(**values["experiment"])
    models = values["matrix"].get("models", [])
    seeds = values["matrix"]["seeds"]
    variants = values.get("variants", {})
    if (not (models or variants) or not seeds or len(set(models)) != len(models)
            or len(set(seeds)) != len(seeds) or set(models) & variants.keys()):
        raise ValueError("Benchmark requires unique case names and a nonempty list of unique seeds")
    cases = {model: replace(base, model=model) for model in models}
    for label, options in variants.items():
        if {"raw", "results", "fixture", "provider_version", "protocol", "seed"} & options.keys():
            raise ValueError("Variants must share dataset, protocol, output directory and seeds")
        cases[label] = replace(base, **options)
    data = load(Path(base.raw), fixture=base.fixture, provider_version=base.provider_version)
    if final:
        require_open_holdout(data.manifest)
    output = Path(base.results) / ("benchmark-" + uuid4().hex[:12])
    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.toml").write_bytes(path.read_bytes())
    source_root = Path(__file__).resolve().parent
    json_write(output / "implementation_hashes.json", {
        source.relative_to(source_root).as_posix(): sha256(source)
        for source in sorted(source_root.rglob("*.py"))
    })
    json_write(output / "dataset_manifest.json", data.manifest)
    per_model = {}
    failed = []
    for model, case in cases.items():
        runs = []
        for seed in seeds:
            try:
                directory = train(replace(case, seed=seed), final=final, data=data)
            except (ValueError, RuntimeError, OSError, ImportError) as error:
                failed.append({"model": model, "seed": seed, "error": str(error)})
                LOGGER.error("%s seed %s failed: %s", model, seed, error)
                continue
            label = "test" if final else "validation"
            metrics = document(directory / "metrics.json")[label]
            print(f"{model} seed {seed}: {directory.name}", flush=True)
            runs.append({"run_id": directory.name, "seed": seed, "metrics": {
                key: metrics.get(key) for key in ("ap", "roc_auc", "f1", "fpr", "brier")
            }})
        summary = {}
        for metric in ("ap", "roc_auc", "f1", "fpr", "brier"):
            observed = [row["metrics"][metric] for row in runs if row["metrics"][metric] is not None]
            summary[metric] = {
                "mean": fmean(observed) if observed else None,
                "std": stdev(observed) if len(observed) > 1 else None, "n": len(observed),
            }
        per_model[model] = {"runs": runs, "summary": summary}
    json_write(output / "summary.json", {
        "fixture": base.fixture, "protocol": base.protocol, "final": final,
        "models": per_model, "failed": failed,
    })
    return output
