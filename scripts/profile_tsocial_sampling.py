"""Profile bounded neighborhood reads from the complete T-Social graph."""
import json
import time
from pathlib import Path

import numpy as np

from argus.data.adapters.t_graph import load, sample
from scripts.benchmark_ibm_phase2 import peak_rss


def main():
    graph, manifest = load(Path("datasets/raw/tsocial/tsocial"), "tsocial")
    output = Path("results/tsocial-phase2/sampling.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    seeds = np.random.default_rng(17).choice(len(graph.labels), 131_072, replace=False)
    results = []
    for fanout in (5, 15):
        rng = np.random.default_rng(17)
        total = 0
        durations = []
        for start in range(0, len(seeds), 512):
            t = time.perf_counter()
            targets = seeds[start:start+512]
            neighbors, pointers = sample(graph, targets, fanout, rng)
            # Gather actual features, as a sampled model input stage would do.
            matrix = graph.features[neighbors]
            if len(pointers) != len(matrix):
                raise ValueError("Unexpected sampled feature cardinality")
            total += len(matrix)
            durations.append(time.perf_counter() - t)
        results.append({"fanout": fanout, "seed_nodes": len(seeds), "sampled_edges": total,
                        "sample_seconds": sum(durations), "seed_nodes_per_second": len(seeds)/sum(durations),
                        "batch_latency_ms_p50": float(np.quantile(durations, 0.5)*1000),
                        "batch_latency_ms_p95": float(np.quantile(durations, 0.95)*1000)})
    value = {"manifest": manifest, "sampling": results, "batch_size": 512,
             "process_peak_working_set_bytes": peak_rss(), "device": "CPU",
             "scope": "Full memory-mapped graph; 131072 randomly selected seed nodes per workload"}
    output.write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(json.dumps(value), flush=True)


if __name__ == "__main__":
    main()
