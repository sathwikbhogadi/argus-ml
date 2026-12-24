# ARGUS research report

## Abstract

ARGUS implements a financial-graph research pipeline with explicit temporal observability, supervised and anomaly-model baselines, calibration, model sensitivity, and delayed-label adaptation. Its first Elliptic comparison evaluated 66 three-seed fits over strict prospective and retrospective feature protocols. The primary time-only baseline outranked static GCN and temporal GNN on the strict holdout, while retrospective XGBoost ranked higher with the release's richer attributes. The results are conditional on the curated Elliptic graph, available label subset, and declared observation-time features.

## Introduction and problem

Financial graph classification combines scarce selected labels, directed dependencies, and evolving activity. ARGUS estimates whether observed records merit human review. The primary question is whether temporal graph context and controlled adaptation improve detection and investigator prioritization on later observations within a comparable compute budget.

## Literature and research questions

Weber et al. provide the Elliptic graph setting and report strong Random Forest performance under their feature convention. Graph convolution, inductive aggregation, and learned attention motivate controlled comparisons. Temporal Graph Networks address interaction-time memory, while Elliptic2 motivates a distinct subgraph prediction task. Combining these methods is an engineering design. Its empirical novelty and effectiveness are unestablished.

RQ1–RQ2 compare topology and historical context on a matched held-out population. RQ3 evaluates anomaly scoring under label scarcity. RQ4 compares frozen and controlled adaptation. RQ5 measures uncertainty and fixed-budget review prioritization. RQ6 tests explanation sensitivity and utility. RQ7 covers consumer GPU resource use. RQ8 requires true subgraph labels and a matched entity baseline.

## Data, mathematics, and architecture

[Datasets and provenance](../DATASETS.md) specify source schemas and availability. [Mathematical foundations](mathematical_foundations.md) detail implemented formulas and background. [Architecture](architecture.md) describes graph construction, feature and graph encoders, learned temporal fusion, calibration, and inference.

## Methodology and leakage control

The [experiment protocol](../EXPERIMENT_PROTOCOL.md) specifies splits, comparisons, prequential scoring, and planned ablations. The [leakage audit](../TEMPORAL_LEAKAGE_AUDIT.md) bounds preprocessing, graph history, labels, and the retrospective feature convention. Logistic Regression, Random Forest, XGBoost, Isolation Forest, and CUDA graph architectures produced recorded fixture results. Evaluation on observed financial data remains pending.

## Results, ablations, and uncertainty

[Real Elliptic results](elliptic_results.md) link holdout and adaptation artifacts, calibration and model sensitivity measurements, and interpretation limits. [Fixture evidence](../EXPERIMENT_REPORT.md) remains separate. The frozen methodology varies topology, temporal context, imbalance loss, calibration, anomaly contributions, traceable feature availability, update policy, replay, sampling, and review ranking in matched comparisons.

## Interpretability, adaptation, and computation

Tabular feature replacement and graph-edge deletion measure changes in predicted scores. The real validation GCN was subjected to joint incident-edge deletion against seeded controls. Delayed-label experiments produced candidate decisions after chronological scoring. Review workflow was verified against the trained checkpoint, and investigator outcome studies remain pending. Torch allocator readings and sampled device-wide XGBoost memory describe different measurements. Large-scale graph sampling outside Elliptic remains untested.

## Limitations, ethics, and next research

The prospective Elliptic protocol excludes opaque source values and relies on end-of-snapshot availability. Label selection, acquisition, limited temporal granularity, and missing feedback times constrain interpretation. See [ETHICS_AND_LIMITATIONS.md](../ETHICS_AND_LIMITATIONS.md). Next research milestones include real-data execution and class support verification, leakage sign-off, matched static and temporal comparisons, adaptation and explanation evaluation, and outcome-dependent uncertainty reporting.

## References

- Weber, M., et al. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*. KDD Anomaly Detection in Finance Workshop. [arXiv:1908.02591](https://arxiv.org/abs/1908.02591)
- Kipf, T. N., and Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks*. [arXiv:1609.02907](https://arxiv.org/abs/1609.02907)
- Hamilton, W. L., Ying, R., and Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs*. [arXiv:1706.02216](https://arxiv.org/abs/1706.02216)
- Veličković, P., et al. (2018). *Graph Attention Networks*. [arXiv:1710.10903](https://arxiv.org/abs/1710.10903)
- Rossi, E., et al. (2020). *Temporal Graph Networks for Deep Learning on Dynamic Graphs*. [arXiv:2006.10637](https://arxiv.org/abs/2006.10637)
- Bellei, C., et al. (2024). *The Shape of Money Laundering: Subgraph Representation Learning on the Blockchain with the Elliptic2 Dataset*. [arXiv:2404.19109](https://arxiv.org/abs/2404.19109)
- Huang, X., et al. (2022). *DGraph: A Large-Scale Financial Dataset for Graph Anomaly Detection*. NeurIPS Datasets and Benchmarks. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/8f1918f71972789db39ec0d85bb31110-Abstract-Datasets_and_Benchmarks.html)
