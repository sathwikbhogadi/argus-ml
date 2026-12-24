"""Compare the outputs of the same trained checkpoint across CPU and CUDA."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from argus.inference import Run
from argus.models.graph_models import score
from argus.utils import json_write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this comparison")
    run = Run(args.run)
    if run.spec.family != "graph":
        parser.error("Supply a trained graph checkpoint")
    cutoff = run.cutoff
    measures = {}
    outputs = {}
    for device in ("cpu", "cuda"):
        network = run.model.to(device)
        score(network, run.scaler, run.config, run.data, run.x, cutoff=min(cutoff, 3))
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        begin = perf_counter()
        raw, latency = score(network, run.scaler, run.config, run.data, run.x, cutoff=cutoff)
        measures[device] = {
            "wall_seconds": perf_counter() - begin,
            "snapshot_p95_seconds": float(np.percentile(latency, 95)),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        }
        outputs[device] = raw
    known = run.data.steps <= cutoff
    np.testing.assert_allclose(outputs["cpu"][known], outputs["cuda"][known], atol=1e-5, rtol=1e-5)
    json_write(args.output, {
        "run_id": run.version, "cutoff": cutoff, "predictions_compared": int(known.sum()),
        "max_absolute_difference": float(np.max(np.abs(outputs["cpu"][known] - outputs["cuda"][known]))),
        "atol": 1e-5, "rtol": 1e-5, "measurements": measures,
    })


if __name__ == "__main__":
    main()
