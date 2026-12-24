# Elliptic temporal leakage audit

## Verified release boundaries

The CSV layout stores a coarse snapshot in column two. The paper describes disjoint snapshots and backward/forward aggregation over payment neighbors. The release contains no event timestamps or label arrival times adequate for an event-time evaluation. The prospective task begins at completion of each published snapshot and assumes the selected graph is observable then. Release curation and label selection may differ from live collection. [Weber et al., sections 2.1–2.2](https://arxiv.org/pdf/1908.02591)

| Visible through snapshot | Nodes | Directed payment edges |
|---|---:|---:|
| 30 | 123,287 | 142,784 |
| 34 | 136,265 | 156,843 |
| 49 | 203,769 | 234,355 |

Verified all edge endpoints against their snapshot membership at those cutoffs. The transaction ID mapping is unique and stable. Train, validation, and test use disjoint transaction IDs and complete snapshots. Both known label classes occur throughout the held-out window, and the validation positive count is 508. Unknown nodes are available for model context but are excluded from supervised loss, threshold selection, and classification metrics. No claimed address-level or wallet-level split is made because the release does not identify wallets.

## Features and fitting

- **Strict prospective primary view.** Only the snapshot number enters the exogenous feature matrix. Sparse message passing sees observed directed edges from the same snapshot only. Attributions on edges refer to sensitivity of the current fitted model.
- **Strict degree ablation.** Log counts of incoming and outgoing edges from the same already-complete snapshot are derived from validated adjacency. This probes the effect of providing summarized topology explicitly. The engineered degrees are excluded from the strict primary view.
- **Retrospective comparison.** The 166 reported columns enter the release-style benchmark along with the published 1–34 / 35–49 boundaries. Anonymized local feature availability cannot be independently certified and the neighborhood block includes forward neighbors. This comparison uses the provider's retrospective feature convention.
- **Preprocessing.** Fit standardization, anomaly percentile references, weights, and model parameters only on the training observation window. Scale later rows using the stored training statistics. Perform threshold selection and Platt fitting using known validation labels only in the prospective protocol.
- **Temporal history.** Align source and destination transactions within each snapshot. Hold at most three earlier snapshots in each primary laptop run, then score the current graph. Rebuild between passes and epochs. No transaction identity carries across snapshots. The sample-cap variant selects edges inside each eligible snapshot from a fixed snapshot-local seeded RNG.
- **Delayed feedback.** Prequential experiments reveal the known provider labels after a simulated two-snapshot delay. Recent and historical promotion gates are separate from a candidate's training rows. Predictions precede any update for the same observed snapshot.
- **Holdout controls.** Evaluation settings and variants are frozen in the experiment configuration. Interpret holdout scores descriptively for the locked comparisons. Additional tuning after inspecting these scores would require a new validation/holdout design.

The complete raw hashes and counts are recorded in the [data manifest](datasets/elliptic_manifest.json). The cutoff-specific audit is in `artifacts/elliptic_temporal_audit.json`. The code tests fit-only scaling, masking, future-feature and future-edge exclusion, temporal checkpoint reconstruction, and delayed-label boundaries.

A direct real-checkpoint replay through snapshot 34 changed 67,504 future feature rows and reversed 77,512 future payment edges in memory. All 136,265 already-observable model scores were exactly equal across both runs. The checkpoint scaler's fitted mean matched the training-only mean. Checkpoint check (local `artifacts/elliptic_checkpoint_leakage_check.json`)

## Phase 2

IBM chronology uses parsed minute-level timestamps and keeps all ties in one split. Account history excludes both the row being scored and every event with its timestamp, regardless of the non-monotonic CSV order. Class labels never feed these features. The batch API applies the same rule to the supplied observation slice. An upload cannot reconstruct history before its first row. Research uploads stage their label column for schema checking, while inference ignores those labels. T-Finance and T-Social are static and supply no prospective timing claims. Elliptic++ real overlap is pending the LFS objects. The original Elliptic holdout remains frozen and was excluded from Phase 2 model fitting and scoring.

IBM investigation graphs show the selected transaction and at most 16 strictly earlier transfers incident to either of its accounts. Case graph history uses batch-local account aliases and does not alter prediction features. A regression test excludes another transaction with the same timestamp.

### Elliptic++ wallet benchmark

Each wallet is evaluated at the end of the snapshot after its first transaction incidence, if that falls within the release. The model consumes direct counts and relation-specific transaction context through that cutoff. The two-step temporal model encodes the two observation snapshots in order. All relationships used for scoring are timestamped by their transaction. The unobserved-time wallet-to-wallet relation is absent from PyG snapshots and modeling. Aggregated release features and all transaction labels are excluded. A wallet has one observation and appears in only one chronological partition. Unknown wallet labels never enter fit, threshold selection or metrics. The dashboard scores historical observations for both known and unknown wallets and exposes no released class labels. Wallet labels are retrospective dataset annotations and have no verified arrival timestamps.
