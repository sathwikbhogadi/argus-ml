# Experiment report

The [real Elliptic report](docs/elliptic_results.md) contains the held-out comparison, delayed-label experiments, system measurements, and links to original real-data artifacts. The fixture results below document independent software verification.

**Evidence below comes from the deterministic ARGUS synthetic fixture.** It tests execution over 1,568 transactions and 1,828 directed edges. Held-out snapshots 35–49 contain 405 known labels. The generator deliberately places extra incoming edges on selected positive rows. The graph scores reflect this engineered structure and cannot establish performance on financial data. The prospective feature-only inputs are the snapshot index, which is identical for all records within a snapshot.

| Model | Runtime | Held-out AP mean ± sample SD | Held-out F1 mean |
|---|---|---:|---:|
| Logistic Regression | CPU | 0.2593 ± 0.0000 | 0.4118 |
| Random Forest | CPU | 0.2593 ± 0.0000 | 0.4118 |
| XGBoost | CPU | 0.2593 ± 0.0000 | 0.4118 |
| Isolation Forest | CPU | 0.2593 ± 0.0000 | 0.4118 |
| GCN | CUDA PyG | 0.7244 ± 0.0092 | 0.4251 |
| GraphSAGE | CUDA PyG | 0.4084 ± 0.0000 | 0.3039 |
| GAT | CUDA PyG | 0.2611 ± 0.0022 | 0.4098 |
| Temporal snapshot GNN | CUDA PyG | 0.7563 ± 0.0208 | 0.4584 |
| Feature, graph, and temporal fusion | CUDA PyG | 0.9295 ± 0.0643 | 0.6758 |
| Autoencoder | CUDA native | 0.2593 ± 0.0000 | 0.4118 |

The seeds were 17, 31, and 47 for each entry. The sample standard deviations capture training-seed variation on one synthetic graph sequence. GAT and GraphSAGE were also validated in checkpoint and causality tests. The CPU benchmark including XGBoost used Python 3.13.14 because the available XGBoost 3.3.0 requires Python 3.12+. GPU training used Python 3.11.9, PyTorch 2.9.1+cu126, and PyG 2.8.1 on the RTX 4050 Laptop GPU.

- Classical CPU benchmark (local `results/benchmark-172ab9e4735c/summary.json`) from [fixture_classical.toml](configs/experiments/fixture_classical.toml).
- Native CUDA benchmark (local `results/benchmark-906acd5b584f/summary.json`) from [fixture_gpu.toml](configs/experiments/fixture_gpu.toml).
- PyG CUDA benchmark (local `results/benchmark-397ee4119944/summary.json`) from [fixture_pyg.toml](configs/experiments/fixture_pyg.toml).
- PyG temporal run (local `results/20261222T094834-6baba6baaa-2fec2d1d/model_metadata.json`), metrics (local `results/20261222T094834-6baba6baaa-2fec2d1d/metrics.json`), resources (local `results/20261222T094834-6baba6baaa-2fec2d1d/resource_usage.json`), and predictions (local `results/20261222T094834-6baba6baaa-2fec2d1d/predictions.parquet`).
- Adaptation decisions (local `results/adapt-20261222T093056-d056333b/decisions.json`) and metrics (local `results/adapt-20261222T093056-d056333b/metrics.json`). The delayed-label fixture evaluated four policies and recorded 10 fitted-candidate decisions with zero promotions.
- Local replay of the trained Logistic Regression checkpoint processed 608 transactions, marked 608 for follow-up under its fixture-selected threshold, and revealed 459 labels by snapshot 49. Running replay again preserves transaction counts and checkpoint.
- Benchmark plot (local `results/fixture_ap.png`) shows the verified CPU and PyG runs using sample standard deviations across seeds.

PyG fixture training took approximately 0.61–10.12 seconds per run, including first-run initialization effects. Peak Torch allocator usage reached 26,735,616 bytes for the fusion configuration. These small snapshots are suitable for executing the code paths. The allocator metric excludes external CUDA allocations, and real-scale throughput and CPU/GPU parity remain open.

Real data results, causal availability audit sign-off, calibration evaluation on observations, multi-window uncertainty intervals, explanation faithfulness comparisons, and controlled research ablations are pending. Acquire and validate the original release before interpreting any hypothesis.

## Phase 2 measured experiments

See the [Phase 2 research report](FINAL_RESEARCH_REPORT.md) for seed-level comparisons, negative outcomes, calibration methodology and drift gates. Aggregate CSV, curves and confusion matrices (local `results/phase2-final/`) ? [GPU and RAM report](PERFORMANCE_BENCHMARK_REPORT.md)

## Final validation extension

The updated benchmark aggregate (local `results/phase2-release/summary.json`) contains 68 recorded fits and constant baselines across four dataset protocols. The nine wallet comparisons used a single identical chronological observation split. Both graph models ran seeds 17, 29 and 41, and the deterministic constant and classical comparison used seed 17. Validation selects thresholds and fits probability calibration. The T-Social extension ran one GraphSAGE seed with fanout five and two complete epochs. The frozen Elliptic benchmark remains separate and its 1,720 recorded artifacts and 91 selection records passed revalidation. [Elliptic++ findings](FINAL_RESEARCH_REPORT.md) ? Persistent IBM rollback (local `results/ibm-rollback-validation/verification.json`)
