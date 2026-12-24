# ARGUS research report

## Abstract and objectives

Phase 2 evaluated ARGUS on IBM AML simulated transaction edges and two independent static graph releases. It tested whether causal account histories improve rare-event ranking, whether graph neighborhoods improve static anomaly classification, and whether controlled updates help during simulator replay. Experiments used an RTX 4050 laptop for PyTorch and XGBoost workloads. The original Elliptic results remain frozen. The benchmark measures detection on supplied labels and simulation outputs.

## Related work and architecture

The Elliptic study established the directed transaction-graph benchmark. GCN, GraphSAGE and GAT implemented in PyTorch Geometric test supervised message-passing alternatives for the new static graph. The sampled GCN uses degree-normalized aggregation on a symmetric local star. GraphSAGE aggregates sampled neighbor features, and GAT estimates attention weights on the sampled edges. A separate IBM event-history GRU encodes up to two strictly earlier timestamp groups per account role and does not share hidden state between rows. IBM anomaly baselines use Isolation Forest and neural reconstruction error. The exploration of supervised/anomaly fusion learns a logistic combination of standardized model scores from the earlier validation half. [Elliptic study](https://arxiv.org/abs/1908.02591) · [GCN](https://arxiv.org/abs/1609.02907) · [GraphSAGE](https://arxiv.org/abs/1706.02216) · [GAT](https://arxiv.org/abs/1710.10903) · [Static graph benchmark](https://proceedings.mlr.press/v162/tang22b.html)

## Research questions and original Elliptic design

Financial graph classification must account for scarce selected labels, directed dependencies, and changing activity. The primary question is whether temporal graph context and controlled adaptation improve detection and investigator prioritization on later observations within a comparable compute budget. The original Elliptic comparison ran 66 fits across strict prospective and retrospective protocols, with seeds 17, 31, and 47. Weber et al. reported strong Random Forest performance under their feature convention. The strict ARGUS time-only baseline outranked the static GCN and temporal GNN, while retrospective XGBoost benefited from richer attributes. These are protocol-specific comparisons on a curated graph and a selected label subset. [Elliptic results](elliptic/results.md)

- **RQ1 and RQ2** test topology and historical context on a matched held-out population.
- **RQ3** evaluates anomaly scoring under label scarcity.
- **RQ4** compares frozen and controlled adaptation.
- **RQ5** measures uncertainty and fixed-budget review prioritization.
- **RQ6** tests explanation sensitivity and investigator utility.
- **RQ7** examines consumer GPU resource use.
- **RQ8** requires true subgraph labels and a matched entity baseline.

Temporal Graph Networks motivate interaction-time memory, and Elliptic2 motivates a separate subgraph task. The [mathematical foundations](mathematical_foundations.md) and [architecture](../development/architecture.md) describe the implemented approach. The [fixture runs](experiment_runs.md) record software verification separately. Investigator outcome studies remain pending.

## Data and experimental method

The full IBM HI-Small simulated release includes 5,078,345 edges and 515,088 bank-account keys. Held-out scores cover 1,015,882 transactions with 1,798 positive simulator flags. Participant identifiers generate observation-time histories without serving as model inputs. Equal-minute groups remained intact. IBM label prevalence changes substantially across date splits. T-Finance is a static financial account anomaly benchmark, and T-Social is a static social relationship graph. The stratified 60/20/20 split supplies exclusive labeled populations and transductive sampling can observe neighboring features across those populations. The original release does not provide a prospective order.

The primary metric is average precision, with a tied constant-score baseline equal to positive prevalence. Thresholds use validation maximum F1. IBM calibrators use a positive-slope validation Platt fit when supported. Seed standard deviations quantify optimization variation on the same split. They are not inferential intervals across populations. A robust temporal comparison would need additional release populations and more independent evaluation windows. The exact feature contract, seeds and partitions are in the [experiment protocol](protocol.md) and [leakage audit](../audits/temporal_leakage.md).

## Held-out results

### IBM AML HI-Small, chronological transaction scoring

| Model | Runs | Mean AP | Seed SD | ROC-AUC | F1 |
|---|---:|---:|---:|---:|---:|
| mlp | 3 | 0.013827 | 0.000886 | 0.7663 | 0.0522 |
| xgboost | 3 | 0.013522 | 0.000000 | 0.8457 | 0.0409 |
| forest | 3 | 0.007367 | 0.000609 | 0.8273 | 0.0198 |
| mlp-local | 3 | 0.005043 | 0.000158 | 0.7326 | 0.0176 |
| event-gru | 3 | 0.002920 | 0.001477 | 0.5511 | 0.0088 |
| logistic-local | 1 | 0.002875 | · | 0.6915 | 0.0066 |
| fusion-logistic-isolation | 3 | 0.002556 | 0.000209 | 0.6598 | 0.0059 |
| logistic | 1 | 0.002266 | · | 0.6243 | 0.0011 |
| constant | 1 | 0.001770 | · | 0.5000 | 0.0035 |
| autoencoder | 3 | 0.001711 | 0.000075 | 0.4686 | 0.0048 |
| isolation | 3 | 0.001371 | 0.000051 | 0.3883 | 0.0018 |

### T-Finance, static account anomaly classification

| Model | Runs | Mean AP | Seed SD | ROC-AUC | F1 |
|---|---:|---:|---:|---:|---:|
| xgboost | 3 | 0.825050 | 0.000000 | 0.9502 | 0.7773 |
| gat (fanout 15) | 3 | 0.818339 | 0.005582 | 0.9460 | 0.7666 |
| forest | 3 | 0.816304 | 0.002119 | 0.9440 | 0.7709 |
| sage (fanout 15) | 3 | 0.793541 | 0.007337 | 0.9417 | 0.7538 |
| gcn (fanout 15) | 3 | 0.773934 | 0.000999 | 0.9400 | 0.7280 |
| sage (fanout 5) | 3 | 0.767778 | 0.010987 | 0.9372 | 0.7186 |
| mlp | 3 | 0.736921 | 0.008356 | 0.9283 | 0.7073 |
| logistic | 1 | 0.685035 | · | 0.9232 | 0.6677 |
| constant | 1 | 0.045859 | · | 0.5000 | 0.0877 |
| autoencoder | 3 | 0.031141 | 0.000886 | 0.3287 | 0.0887 |
| isolation | 3 | 0.030595 | 0.001542 | 0.3075 | 0.0893 |

### T-Social, static anomalous-node feature baseline

| Model | Runs | Mean AP | Seed SD | ROC-AUC | F1 |
|---|---:|---:|---:|---:|---:|
| logistic | 1 | 0.072829 | · | 0.7221 | 0.1739 |
| constant | 1 | 0.030147 | · | 0.5000 | 0.0585 |

## Ablations and negative findings

IBM's MLP improved from 0.005043 to 0.013827 AP when the two prior-account count features were included. Logistic regression AP fell from 0.002875 to 0.002266 with the same feature addition. The exploratory event GRU averaged 0.002920 AP, with seed scores of approximately 0.001573, 0.002687 and 0.004499. Its richer recurrence did not beat the simpler history MLP. Isolation Forest and autoencoder reconstruction had mean AP below the simulator prevalence baseline. Exploratory logistic?Isolation Forest fusion averaged approximately 0.002556 AP. This small difference relative to history logistic should not be treated as an independently confirmed gain. These findings keep the case for temporal modeling contingent on graph construction, supervision and validation design.

On T-Finance, GAT averaged 0.818339 AP, compared with 0.736921 for the MLP and 0.825050 for XGBoost. Graph features helped the sampled neural comparators under the documented protocol. Random Forest achieved 0.816304 AP. Reducing the GraphSAGE fanout from 15 to 5 reduced mean AP from 0.793541 to 0.767778. Wall time varied across machines and concurrent workloads, so use the dedicated T-Social sampling profile for the clearer fanout throughput comparison. Both unsupervised methods scored below the static prevalence baseline. T-Social's full-population feature-only logistic baseline obtained 0.072829 AP against the constant baseline of 0.030147.

## Frozen Elliptic investigation

The automated historical audit reverified 1,720 hashed files and checked 91 historical decision records. The held-out comparisons remain strict prospective logistic AP 0.091, GCN AP 0.077, temporal GNN AP 0.060, and retrospective XGBoost AP 0.809 under a wider feature contract. The strict feature allowlist, sparse within-snapshot graph structure, varying prevalence, scarce illicit labels and uneven validation convergence are documented possible contributors. Development window comparisons produced mixed findings. The evidence cannot isolate a single causal explanation. [Elliptic analysis](elliptic/development_findings.md) · Frozen audit output (local `artifacts/elliptic-selection-audit-phase2.json`)

## Calibration, uncertainty, and investigations

IBM artifacts preserve validation-derived thresholds, uncalibrated and calibrated evaluation metrics when applicable, reliability points and operational budgets. The Brier score can appear small under a rare class because most observations have label zero. Inspect the reliability records, prevalence and average precision together. The console exposes calibrated estimates, predictive entropy, and exact additive raw log-odds contributions for the two portable logistic models. The supervised ranking score and the review outcome remain distinct. IBM flagged-case graphs show the selected transaction and up to 16 earlier transfers linked to the sender or recipient, with batch-local account aliases. The original Elliptic graph evidence method is retained. A positive report or model score warrants human review under the documented task semantics.

## Delayed-label and drift study

Using 11 windows and 48-hour simulated replay feedback, frozen SGD averaged 0.002198 pooled AP. Periodic and drift-triggered refits each recorded 0.002167. Replay-assisted updates recorded 0.002259. Two periodic and drift candidates and three replay candidates passed the gates. PSI fired in all 11 windows and consequently did not discriminate periodic from drift-triggered scheduling. Historical and mature recent AP guarded each promotion. The largest two windows contain over 93% of test rows. These runs provide limited evidence about adaptation. An IBM checkpoint rollback exercise was not recorded. Replay metrics and decisions (local `results/ibm-hi-small-phase2/continual.json`)

## Performance, limitations, and reproduction

The RTX 4050 executed IBM MLP, autoencoder, event GRU, XGBoost and T-Finance graph models. The largest logged ARGUS PyTorch reservation in this phase was approximately 138 MiB for the GRU, excluding driver and other applications. T-Social was memory-mapped and sampled on CPU. See resource counters, execution conditions and artifacts in the [performance report](performance.md). A full T-Social GNN run, measured mixed-precision parity and independent live deployment remain open.

IBM's synthetic positives and the publisher graph anomaly tags lack evidence for production prevalence, money saved, protected-group fairness or actual illicit conduct. At the initial Phase 2 benchmark, Elliptic++ LFS payloads and DGraph-Fin files were unavailable. The later Elliptic++ validation is reported below. Elliptic++ shares Elliptic provenance. The results establish an engineering comparison across a few research settings. The [readiness report](../audits/release_readiness.md) records release blockers.

Reproduce acquisition, training, reporting, checkpoint export and the built frontend with the [Phase 2 commands](reproduction.md#phase-2-multi-dataset-research). Raw data and trained outputs remain local. [Licenses and provenance](datasets.md) · Benchmark summary and figures (local `results/phase2-final/`)

## Final Elliptic++ and T-Social follow-through

The full official Elliptic++ release passed the publisher-hash and full schema checks. All 203,769 transactions and 234,355 directed transaction relations overlap with the original Elliptic benchmark. They contribute typed context to a separate wallet task. The wallet experiment uses only observed transaction incidence and snapshot time, with splits 1–30, 31–34 and 35–49. Test metrics cover 91,700 known wallets, including 4,706 illicit labels. The evaluation baseline is positive prevalence. See the [release validation details](../audits/dataset_validation.md) and [availability audit](../audits/temporal_leakage.md).

| Model | Runs | Test AP | Seed SD |
|---|---:|---:|---:|
| temporal-sage | 3 | 0.555571 | 0.009665 |
| relation-sage | 3 | 0.550617 | 0.003216 |
| forest | 1 | 0.168011 | · |
| logistic | 1 | 0.162799 | · |
| constant | 1 | 0.051320 | · |

The static relational model and its temporal extension outperformed the two local transaction-count baselines under this wallet protocol. The temporal mean exceeded the static mean by about 0.005 AP and had greater seed spread. The run does not establish a robust temporal improvement. The benchmark tests one-hop transaction context under retrospective public wallet labels. It makes no independent cross-dataset generalization claim against original Elliptic.

A full-sized T-Social GraphSAGE pilot used directed sampled neighborhoods and the same static split as the logistic baseline. The pilot achieved 0.176895 AP on 1,156,213 test nodes, versus 0.072829 for logistic and 0.030147 prevalence. This is a single seed and two complete epochs over the training partition. It provides evidence of feasibility on the laptop, while an independent seed comparison remains future work. Updated benchmark summaries, curves and confusion matrices (local `results/phase2-release/`)

The persistent IBM replay rollback drill recreated the first eligible approved update on delayed simulator labels. Recent-gate AP increased from 0.001418 to 0.001456 and historical-gate AP increased from 0.001297 to 0.001332. SQLite persisted both versions and the promotion evidence. A separate process restored the initial version with bit-exact parity over 2,048 real probe scores. This drill used a separate registry and left the IBM investigation models and historical replay outputs intact. Rollback verification (local `results/ibm-rollback-validation/verification.json`)

The dashboard now serves recorded held-out observations for 289,674 Elliptic++ wallets across four trained models. Prediction outputs carry the observation snapshot, probability, predictive entropy, review recommendation and bounded observed relationship context. The release keeps addresses and predictions local.

## References

- Weber, M., et al. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*. KDD Anomaly Detection in Finance Workshop. [arXiv:1908.02591](https://arxiv.org/abs/1908.02591)
- Kipf, T. N., and Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks*. [arXiv:1609.02907](https://arxiv.org/abs/1609.02907)
- Hamilton, W. L., Ying, R., and Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs*. [arXiv:1706.02216](https://arxiv.org/abs/1706.02216)
- Veličković, P., et al. (2018). *Graph Attention Networks*. [arXiv:1710.10903](https://arxiv.org/abs/1710.10903)
- Rossi, E., et al. (2020). *Temporal Graph Networks for Deep Learning on Dynamic Graphs*. [arXiv:2006.10637](https://arxiv.org/abs/2006.10637)
- Bellei, C., et al. (2024). *The Shape of Money Laundering: Subgraph Representation Learning on the Blockchain with the Elliptic2 Dataset*. [arXiv:2404.19109](https://arxiv.org/abs/2404.19109)
- Huang, X., et al. (2022). *DGraph: A Large-Scale Financial Dataset for Graph Anomaly Detection*. NeurIPS Datasets and Benchmarks. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/8f1918f71972789db39ec0d85bb31110-Abstract-Datasets_and_Benchmarks.html)
