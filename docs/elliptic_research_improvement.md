# Elliptic research improvement and holdout closure

## Frozen evidence

The result inventory (local `artifacts/elliptic-historical-result-freeze.json`) records SHA-256 hashes for 1,720 existing result files, including unsuccessful and fixture runs. The historical audit (local `artifacts/elliptic-selection-audit.json`) reverified every hash. The [previous holdout analysis](elliptic_results.md) remains the record for snapshots 35–49. New benchmarking and training reject final scoring for Elliptic, and its new adaptation runs end by snapshot 34. Historical artifacts and the existing checkpoint remain readable for review.

## Baselines and why the temporal model struggled

In the frozen known-label holdout there were 1,083 positives among 16,670 transactions. A constant score has AP equal to the observed 0.0650 prevalence. The original time-only Logistic Regression delivered .0912 AP, GCN .0770, and temporal GNN .0603. Relative to prevalence these are approximately 1.40×, 1.19×, and 0.93×. The earlier .8086 XGBoost AP used the publisher's retrospective feature matrix, which includes forward-neighbor aggregates. Its score does not estimate the improvement from a strictly observable feature set. [Original methodology](https://arxiv.org/pdf/1908.02591)

- The strict main experiment supplied the same time feature to every node in a snapshot. That baseline ranks time periods and has no ability to distinguish transactions within a period. With identical local inputs, mean-aggregating representations can be nearly uniform. GCN degree normalization introduces variation, but an identifier or snapshot-wide latent vector is a limited description of transaction behavior.
- The prior temporal architecture concatenates one context shared by all current nodes to their embeddings and passes the concatenation to a linear head. At fixed model weights, context adds the same logit offset to every transaction in its snapshot. It can change ranking across snapshots. It cannot directly re-rank transactions within a snapshot.
- All 34 observed development snapshots are individually weakly connected and have no isolated nodes or multi-node strongly connected components. Of 136,265 development transactions, 34,738 have no incoming edge and 24,018 have no outgoing edge. There are no graph edges across snapshots. Directed reachability limits message passing even though each snapshot is weakly connected. The temporal encoder summarizes earlier snapshots independently of transaction identity. Directed connectivity (local `artifacts/elliptic-directed-connectivity.json`)
- Positive prevalence among known labels changed substantially across periods. Original prospective training prevalence was 10.98%, calibration was 17.00%, and holdout was 6.50%. In the new development folds, labeled prevalence was 8.21%, 22.24%, and 17.00%, with maximum topology-feature KS distances of .062, .160, and .072. These are descriptive distribution checks on dependent graph observations.
- The original primary runs used 20 fixed epochs. Median saved first-to-last training loss was 1.23481 to 1.06437 for GCN, and 1.23653 to 1.06368 for temporal. In both families the median lowest-loss epoch was 19. This shows optimization progress and leaves generalization convergence open. A longer budget would require comparison inside development windows.

## Development-only results

Each fold has distinct fitting, calibration, and evaluation periods. Cutoffs are train 20 / calibration 22 / evaluate 23–24, then 24 / 26 / 27–28, then 28 / 30 / 31–34. Directed degree, reciprocity, neighbor-degree means, and two-step walk counts use only topology of the completed snapshot. A same-snapshot aggregate is available only after snapshot close. None of these results scores the frozen holdout.

| Evaluation snapshots | Constant AP | Random ranking AP, 100 draws | Time logistic raw AP | Time + directed topology logistic raw AP | Directed topology boosted raw AP |
|---|---:|---:|---:|---:|---:|
| 23–24 | .0821 | .0854 | .1106 | .1025 | .1155 |
| 27–28 | .2224 | .2307 | .2824 | .7242 | .2242 |
| 31–34 | .1700 | .1729 | .1623 | .3373 | .3485 |

The random ranking means differ slightly from the constant baseline because of finite ranked samples. The 27–28 fold has 490 labeled transactions, so its large logistic lift warrants particular caution. Topology helped in several comparisons and does not establish independent generalization. Rolling metrics including calibration and within-snapshot AP (local `artifacts/elliptic-rolling-development.json`)

Platt fits on the three calibration windows reversed the time-only score ordering, with slopes −2.270, −.212, and −2.349. Brier and AP can move in different directions. For example, in windows 23–24 Platt improved time-only Brier from .1792 to .0766 while AP declined from .1106 to .0717. Isotonic calibration can introduce ties, and its results are recorded alongside raw and Platt scores. Probability calibration should be evaluated separately from ranking, with slope and ties reported.

A matched CUDA study used the same causal inputs, six epochs, and seed 17. The gated variant multiplies a node representation by one plus the hyperbolic tangent of earlier context before its linear head. This preserves the parameter count while letting context change within-snapshot ranking.

| Evaluation snapshots | Static GCN raw AP | Additive temporal raw AP | Interactive temporal raw AP |
|---|---:|---:|---:|
| 23–24 | .0762 | .0809 | .0802 |
| 27–28 | .4178 | .4835 | .4903 |
| 31–34 | .2798 | .2615 | .2676 |

The interaction sometimes improved over the additive temporal head. It still fell below static GCN in the latest development fold. The comparison uses one seed, an intentionally short budget, and three windows on the same release. Training histories and matched results (local `artifacts/elliptic-temporal-development.json`)

## Historical model-selection audit

The audit reproduced 58 prospective decision thresholds from stored validation rows 31–34 and confirmed fixed thresholds in 33 retrospective runs. It reproduced all 51 saved Platt fits for which raw validation scores were present. Nine audited prospective runs had negative Platt slopes. Artifact checks found no threshold or calibrator mismatch. The predeclared console model is the prospective seed-17 GCN, and retrospective families used fixed settings. Historical adaptation intentionally used already revealed labels within a prequential protocol. That is distinct from selecting a static model on the holdout. Artifacts corroborate recorded controls and cannot establish whether any undocumented manual decisions occurred.

## Development-only continual learning

The new prequential run fits through step 18, reserves 19–20 for historical checks, and evaluates 21–34 using the existing simulated two-window label delay. Historical-periodic and drift-triggered policies share the candidate-data rule. An ungated periodic control deploys fitted candidates directly, so the effect of the gates can be observed.

| Policy | Pooled development AP | Raw Brier | Promoted |
|---|---:|---:|---:|
| Frozen | .17693 | .79119 | 0 |
| Periodic recent-only with gates | .17693 | .79119 | 0 |
| Periodic history with gates | .17693 | .79119 | 0 |
| Drift-triggered history with gates | .17693 | .79119 | 0 |
| Periodic with replay and gates | .17693 | .79119 | 0 |
| Periodic history without gates | .14218 | .67781 | 5 |

Gates kept the same model on all scored windows. The ungated control lost ranking quality even as its raw weighted-model probabilities improved on squared error. All raw Brier scores were poor in this time-only study. The previous holdout's zero promotions and negative results remain in their original artifacts. Development adaptation results (local `results/adapt-20261222T112145-3caad97e/metrics.json`) · Candidate decisions (local `results/adapt-20261222T112145-3caad97e/decisions.json`)
