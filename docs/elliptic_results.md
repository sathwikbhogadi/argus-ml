# Elliptic held-out evaluation

## Design

All registered model families ran at seeds 17, 31, and 47 in each protocol (66 primary fits). Both protocols score the same held-out snapshots 35–49 and the same 16,670 known labels, including 1,083 illicit labels. Their training windows and feature availability differ. The prospective primary feature is the observed snapshot index, with sparse end-of-snapshot graph structure supplied to graph encoders. The retrospective benchmark uses the original 166 columns, including the 72 backward/forward neighbor aggregates, and follows the published 1–34 training boundary. [Frozen plan](../configs/experiments/elliptic/holdout_freeze.md) · [Source methodology](https://arxiv.org/pdf/1908.02591)

| Model | Prospective AP ± SD | Prospective F1 | Retrospective AP ± SD | Retrospective F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | .0912 ± .0000 | .0000 | .2663 ± .0000 | .3143 |
| Random Forest | .0650 ± .0000 | .1220 | .7934 ± .0013 | .7621 |
| XGBoost | .0650 ± .0000 | .1220 | .8086 ± .0000 | .7765 |
| MLP | .0912 ± .0000 | .0000 | .4809 ± .0914 | .5465 |
| Isolation Forest | .0650 ± .0000 | .1220 | .0363 ± .0005 | .0072 |
| Autoencoder | .0650 ± .0000 | .1220 | .0381 ± .0001 | .0267 |
| GCN | .0770 ± .0036 | .0276 | .4380 ± .0179 | .4569 |
| GraphSAGE | .0609 ± .0008 | .1175 | .5460 ± .0124 | .5419 |
| GAT | .0912 ± .0001 | .0000 | .5004 ± .0478 | .5007 |
| Temporal snapshot GNN | .0603 ± .0039 | .1236 | .4474 ± .0227 | .4098 |
| Fusion | .0623 ± .0005 | .1281 | .6232 ± .0382 | .5469 |

The strict results do not support improved ranking from the primary static GCN or temporal model over the time-only Logistic Regression baseline. Some models made no positive decisions at their validation-selected thresholds, while others flagged every labeled record. The best retrospective rankings came from XGBoost and Random Forest with release attributes whose contemporaneous availability cannot be verified. The two protocols answer different evaluation questions. These observations do not establish live-detection performance, cost savings, or generalization to another network.

The MLP reached its fixed 20-iteration budget with a convergence warning. The Isolation Forest and autoencoder output training-reference percentiles, so Brier and ECE are omitted for their anomaly scores.

## Primary artifacts and system use

- Prospective CPU (local `results/benchmark-6b2f9a8da209/summary.json`), Torch CUDA (local `results/benchmark-bdd7ffb7af89/summary.json`), XGBoost CUDA (local `results/benchmark-4123c45a067c/summary.json`), and AP plot (local `artifacts/elliptic_prospective_ap.png`).
- Retrospective CPU (local `results/benchmark-e5fc4ee7f138/summary.json`), Torch CUDA (local `results/benchmark-05beeda9b831/summary.json`), XGBoost CUDA (local `results/benchmark-c78185ef2532/summary.json`), and AP plot (local `artifacts/elliptic_retrospective_ap.png`).
- Local investigation checkpoint (local `results/20261222T101655-35a82a8dbd-09f00bac/model_metadata.json`), holdout metrics (local `results/20261222T101655-35a82a8dbd-09f00bac/metrics.json`), predictions (local `results/20261222T101655-35a82a8dbd-09f00bac/predictions.parquet`), and calibration and discrimination plots (local `artifacts/elliptic_gcn_holdout.png`).

PyTorch 2.9.1+cu126 and PyG 2.8.1 trained on the RTX 4050 profile. The longest primary Torch fit was 44.02 seconds, and the largest recorded Torch allocator peak was 56.14 MiB. Peak process RSS across the primary matrix was 2.10 GiB including CSV ingestion. Torch allocator readings exclude driver allocations and other GPU processes. XGBoost 3.3.0 on Python 3.13.14 verified fitted device `cuda:0` in all six runs, training in 0.37–2.14 seconds and scoring host arrays on CPU. Its largest sampled device-wide usage was 345 MiB, including other processes and driver use. sklearn baselines ran on CPU. Timings include local contention and initialization, and are descriptive per run. [XGBoost GPU configuration](https://xgboost.readthedocs.io/en/stable/gpu/index.html)

## Adaptation, sensitivity, and replay

The prequential experiment (local `results/adapt-20261222T102020-9d4382c3/metrics.json`) used simulated two-snapshot label delays. Five policies shared the initial Logistic Regression model, and 26 candidate decisions (local `results/adapt-20261222T102020-9d4382c3/decisions.json`) produced zero promotions under the historical and recent gates.

A validation perturbation check (local `artifacts/elliptic_graph_faithfulness.json`) measured mean joint raw-score change of .00801 for two selected high-sensitivity edges and .00462 for seeded same-node controls on 16 observation-time cases. Edge deletion can change the input distribution. The check measures sensitivity of this model to a constructed perturbation.

The local replay database (local `artifacts/elliptic_replay.sqlite`) contains 80,482 scores, 9,748 review alerts, and 18,712 label reveals through snapshot 49. A second replay preserved those counts. This is historical replay. The 9,748 alerts are model-prioritized records, not confirmed illicit transactions. The console read-only browser test used this real checkpoint and left review labels untouched.

## Ablations and extension

The 18 ablation fits (local `results/benchmark-3b5d118d5806/summary.json`) and paired results (local `results/elliptic-research-8bdd7264/ablations.json`) use the same prospective holdout. Intervals resample five fixed temporal blocks of three snapshots, preserving transactions from the same snapshot together. The 750 draws quantify descriptive variability conditional on this one curated release and the fixed training seeds.

| Comparison | Variant minus reference AP | Paired 95% interval |
|---|---:|---:|
| A1 GCN versus time-only Logistic Regression | −.01416 | [−.04155, −.00504] |
| A2 Temporal GNN versus static GCN | −.01668 | [−.04091, .01120] |
| A3 Fusion with versus without standardized feature-distance branch | +.00001 | [−.00027, .00043] |
| A4 Weighted versus unweighted GCN | −.00124 | [−.00292, −.00028] |
| A5 Focal versus weighted GCN | −.00499 | [−.01635, .00702] |
| A10 Incoming cap of eight versus full sparse GCN | +.00394 | [−.00023, .00885] |
| A11 GCN with versus without observed degrees | +.00139 | [−.03034, .02876] |
| A11 Logistic Regression with versus without observed degrees | −.01029 | [−.05280, .03775] |

The incoming cap retained 195,672 of the 234,355 released payment edges across all observation snapshots. It reduces edge count without batching or dropping transaction nodes. A6 reduced mean GCN Brier score from .33924 before Platt scaling to .06839 afterward. Under A7–A9, all five prequential policies shared AP .05956 because none of the candidate models passed the promotion gates. Under A12, all three ranking policies yielded identical precision at budgets of 100, 500, and 1,000 (4.0%, 7.8%, and 9.5% respectively) for the chosen seed-17 GCN on known labels. Stable ties use ascending transaction IDs. The three-model calibrated ensemble had AP .07827, Brier .06817, and mean member standard deviation .01287 on that same cohort.

Prospective comparison and variants (local `results/elliptic-research-8bdd7264/summary.json`) · Retrospective comparison (local `results/elliptic-research-8bdd7264/retrospective.json`)

## Masked feature pretraining and device parity

The limited-label validation extension (local `results/benchmark-04b929af367b/summary.json`) used 2,690 training labels, including 295 illicit examples, and train-only masked reconstruction on the snapshot degree feature view. Mean validation AP across three seeds was .28271 ± .01673 from scratch and .28520 ± .01297 with pretraining. The difference is small relative to seed variability. The validation-only extension did not score the final holdout.

The device parity check (local `artifacts/elliptic_cpu_cuda_parity.json`) scored all 203,769 transactions with the same saved seed-17 GCN on both CPU and CUDA. The largest probability difference was 5.07 × 10⁻⁷, within the configured 10⁻⁵ tolerance. One warmed local pass took .727 seconds on CPU and .533 seconds on CUDA, with 15.63 ms and 8.78 ms snapshot p95 latency, respectively. This single measurement describes the tested workstation and checkpoint.
