# ARGUS Phase 2 performance benchmark

The RTX 4050 Laptop GPU reported 6,141 MiB total VRAM. Windows had 15.71 GiB physical RAM and the initial audit showed 3.12 GiB available. There was 202.13 GiB free on the workspace volume before extraction. PyTorch 2.9.1+cu126 completed real workloads. Warmup, concurrent load, Windows file caching and allocator scope affect these figures.

| Workload | Recorded resources |
|---|---|
| IBM HI-Small MLP with history | Mean 8.09 s training across three seeds. 24.8 MiB peak PyTorch allocation and 46.0 MiB reserved. |
| IBM event-history GRU | 52?70 s training across three seeds. Up to 93.9 MiB PyTorch allocation and 138.0 MiB reserved. Peak process working set up to 2,429.5 MiB. |
| T-Finance GCN, fanout 15 | Mean 27.37 s training. About 22.6 MiB PyTorch peak allocation and 24.0 MiB reserved. |
| T-Finance GAT, fanout 15 | Mean 51.26 s training. About 22.1 MiB PyTorch peak allocation and 28.0 MiB reserved. |
| T-Finance autoencoder | Recorded peak process working sets of 1,482?1,487 MiB. About 17.5 MiB peak PyTorch allocation and 22.0 MiB reserved. |
| IBM / T-Finance XGBoost 3.3.0 | CUDA training confirmed. XGBoost emitted a device-mismatch warning during CPU-input prediction and used a DMatrix path. Per-process VRAM was not measured for this backend. |
| T-Social sample-and-fetch, fanout 5 | 131,072 CPU seed nodes, 655,360 sampled edge entries, 148,703 seeds/s, p50 3.50 ms and p95 5.84 ms per 512 seeds. |
| T-Social sample-and-fetch, fanout 15 | Same seed nodes, 1,966,080 sampled edge entries, 92,946 seeds/s, p50 5.09 ms and p95 9.09 ms. |

GPU allocations report the PyTorch process allocator. Peak RAM reports the Windows working set, which includes mapped pages where resident. Early sessions missed the process-RSS metric due to the Windows handle binding. The later measured figures are preserved as separate runs. Native API wall-clock and CSV/PDF export measurements should be interpreted independently of batched model inference throughput. The Intel/AMD host and other application video usage are outside the reported process counters.

The streamed archive copy and memory-mapped graph avoid moving the complete large graph onto the GPU. Neural jobs checkpoint every epoch using an atomic rename and resume with a matched configuration. Full-batch GPU memory parity, automatic out-of-memory recovery, mixed precision and T-Social full-scale graph-network training were not measured in Phase 2. Per-model measurements (local `results/phase2-final/`) ? T-Social profiling run (local `results/tsocial-phase2/sampling.json`)

## Final GPU validation runs

| Workload | Measured resource use |
|---|---|
| Elliptic++ relation-sage | Three seeds. 4.78?11.59 s fit, about 28 MiB PyTorch reserved, 1,283 MiB peak working set. |
| Elliptic++ temporal-sage | Three seeds. 5.63?6.77 s fit, 44 MiB PyTorch reserved, 1,343 MiB peak working set. |
| T-Social GraphSAGE | Seed 17 on the full static split with fanout 5 and mini-batches of 2,048. Two epochs in 42.87 s. 46 MiB PyTorch reserved, 3,174 MiB peak process working set. Held-out inference covered 1,156,213 nodes in 3.70 s. |

The allocator figures exclude runtime/driver allocations outside the PyTorch allocator. The T-Social working set includes resident memory-mapped data. Full graph arrays remained host-side. Elliptic++ artifacts (local `results/elliptic-plus-observed/`) ? T-Social pilot metrics (local `results/tsocial-phase2/sage-17-5/metrics.json`)
