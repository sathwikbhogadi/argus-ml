# ARGUS model card

The implemented task scores Bitcoin transaction nodes at a released Elliptic snapshot boundary. The prospective primary model input is the snapshot index and the observed payment graph. The retrospective model input is the 166-field release convention. A frozen seed-17 prospective GCN is wired into the local console. In the real held-out comparison the strict GCN and temporal GNN ranked below the time-only Logistic Regression baseline. [Real Elliptic results](docs/elliptic_results.md)

Risk scores may be validation-fitted Platt estimates, uncalibrated classifier scores, or training anomaly percentiles. The metadata declares which applies. Entropy is provided for calibrated probability outputs. Review thresholds are selected by validation F1 for prospective runs. Feature replacement and bounded edge deletion report score sensitivity. In this held-out release Platt calibration lowered Brier error against the raw weighted GCN. Evaluation is limited to the curated Elliptic release and known-label cohort.

Intended use is controlled research and staged review. Human review and independent corroboration are required. Out-of-scope uses include identity attribution, enforcement, and financial decisions from model output alone.

## Phase 2 IBM AML model artifacts

Two exported logistic baselines use numeric JSON weights, intercept, feature contract, Platt parameters when present, and a validation-selected alert threshold. The export checks score and probability agreement against the fitted local checkpoints on 4,096 validation inputs per model. Both models score simulator transactions. Their uncertainty is predictive entropy of the probability estimate. The account-history model requires chronologically complete supplied history for comparable features. Contributions are additive in raw model log-odds. Case review does not change the models. The original graph checkpoint and Elliptic card still describe the separate Elliptic investigation task.
