# ARGUS experiment protocol

Status: the first real-data comparison is frozen to the validated release and the recorded configurations in [holdout_freeze.md](configs/experiments/elliptic/holdout_freeze.md). The [validation report](DATA_VALIDATION_REPORT.md) records coverage and input fingerprints.

## Populations and observability

Elliptic prediction units are Bitcoin transactions. Class 1 is illicit and class 2 is licit. Unknowns contribute to graph structure and eligible unsupervised training. Only known labels contribute to supervised loss and metrics. Report known and unknown counts by split and snapshot. Labeled-population metrics do not estimate error over unknowns without selection assumptions.

- **Prospective.** Train on snapshots 1–30, select thresholds and calibrate on 31–34, and hold out 35–49. Confirm both classes and report support before tuning. The default conservative view uses only the snapshot index and, for graph models, directed payment edges in snapshots observed through the scoring cutoff. Source feature provenance is insufficient to certify the anonymous local values individually. The index-only baseline measures performance from the time covariate, and its topology-derived counterpart uses the same exogenous input. Scoring is conditional on end-of-snapshot graph observability.
- **Published benchmark style.** Use the original 166 reported features including the snapshot index and published 1–34 / 35–49 boundaries. Use a fixed configuration or select it with an inner chronological holdout within 1–34 before refitting. Annotate any departure from the source models and optimization. The 72 neighbor aggregates include forward neighbors. Benchmark scores support this retrospective convention. [Weber et al. (2019), sections 2 and 4](https://arxiv.org/pdf/1908.02591)
- **Causality.** Predict by snapshot after its observed graph is available. Ignore input row order as a time signal. Reset recurrent state independently and advance it through chronological features and edges. Use no test labels for model choice. Fit transforms on training rows only. Freeze chronological cutoffs before creating prediction artifacts.

## Comparisons and analysis

Compare feature-only models, static GNNs, temporal GNNs, and the proposed composite on matched populations. Predeclare search budgets, losses, epochs, feature sets, neighborhood settings, and early stopping. Report seeds 17, 31, 47 for substantive stochastic comparisons when feasible. Report means, standard deviations, and paired uncertainty intervals by contiguous snapshot blocks. Report block size and avoid IID resampling of nodes. Preserve negative and inconclusive results.

Report AP, precision, recall, F1, precision and recall at fixed K, ROC-AUC, FPR, FNR, MCC, balanced accuracy, confusion, Brier score, calibration bins, per-snapshot metrics, latency percentiles, runtime, memory, and size where measured. Rank by probability or by anomaly score with the semantics declared. Select decision thresholds on validation and document ties. Report ranking cost under multiple fixed review budgets. Use an internal chronological partition or cross-fitting when jointly tuning, calibrating, and stacking. Provide A1–A12 component comparisons with other factors fixed where possible.

## Adaptation and explanation

Freeze the initial model. Score each snapshot before revealing delayed labels. Elliptic release timestamps for labels are absent. Simulated delays are synthetic. Compare frozen, periodic, periodic with historical training, drift-triggered with historical training, and replay-assisted updates with the same revealed labels. Compare periodic-history and drift-history to hold the candidate training pool fixed. Compare candidate and incumbent on disjoint recent and historical gates and store all decisions. Evaluate retention, drift alert rate, calibration, and difference in prequential AP. For explanations compare joint deletion of high-sensitivity incident edges to seeded deletion controls using only observation-time inputs.

## Artifacts

Save the config, environment, immutable input fingerprint, split specification, fit metadata, outputs, timing, errors, and trusted local checkpoint references under unique run IDs. Keep fixture runs and observed-data runs distinct in reports. Restrict record-level artifacts to approved local storage.

## Phase 2 comparisons

The full HI-Small transaction table uses approximately 60/20/20 by volume with equal-minute groups kept intact. Exact train/validation/test counts are 3,046,861 / 1,015,602 / 1,015,882. Their label counts are 2,297 / 1,082 / 1,798. Account histories omit the current observation group. All models use the same test rows. Logistic and MLP history ablations remove two history features while retaining the exact transaction inputs. The primary score is average precision. Fit probability calibration and choose the F1 operating threshold with validation labels. Models trained on a fixed epoch budget use final checkpoints consistently, without test-based early stopping.

T-Finance is a static transductive node task. Use the fixed stratified 60/20/20 split with split seeds 17 and 18. Sample outgoing neighbors per seed with replacement and record fanout. GCN uses a symmetric sampled star and GraphSAGE/GAT use neighbor-to-seed messages along the reversed outgoing relationship. Static labels and features carry no release timestamps. Compare the 5 and 15 fanout GraphSAGE runs using identical splits and paired initialization seeds. Report the different tasks and protocols separately. Stochastic model runs use seeds 17, 29, and 41. Deterministic baselines use one fit. Prespecified XGBoost seeds can have identical results when objective and sampling are deterministic.

IBM prequential adaptation runs are a separate protocol. Start from a completed historical training epoch with historical labels available. The simulator applies a 48-hour reveal delay to replay-window labels. Write each window's predictions with its incoming model before any update. Candidate training rows must have matured before the recent gate window and be available to the updating policy. Promotion requires an improvement on the recent gate and no degradation in historical AP. PSI is an unlabeled feature monitor and serves as a trigger, with no implication that conditional label behavior changed.
