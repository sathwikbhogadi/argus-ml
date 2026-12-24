# ARGUS development plan

ARGUS — Adaptive Temporal Graph Intelligence for Financial Crime Detection

See beyond the transaction.

1. Audit environment and establish a local package with CLI, registries, and hardware profiles.
2. Verify and acquire Elliptic. Validate immutable raw CSVs, record file hashes and coverage, then construct distinct prospective and benchmark graph views.
3. Train fixed classical and anomaly baselines. Save run manifests, evaluation outputs, and trusted local model artifacts.
4. Train static PyG and snapshot-temporal models. Compare matched splits before extending to pretraining, fusion, calibration, and explanation faithfulness.
5. Run prequential delayed-label comparisons. Record drift indicators, candidate metrics, decisions, and rollback versions.
6. Validate optional dataset adapters against permitted releases. Keep them outside the critical path.
7. Serve trusted artifacts through bounded investigation APIs. Connect local replay, feedback, and the investigation console.
8. Run matched research comparisons and ablations. Measure resource costs and verify deployment and publication readiness.

[Project status](PROJECT_STATUS.md) tracks deliverables, acceptance evidence, and prerequisites. [Experiment protocol](EXPERIMENT_PROTOCOL.md) governs tuning, observability, and held-out comparisons.

## Phase 2 continuation

Phase 2 complete-data runs have separate output roots and do not re-open Elliptic's historical test set. Remaining evidence gates include Elliptic++ LFS object acquisition and overlap audit, DGraph-Fin acquisition if desired, a full graph-network benchmark on T-Social, broader IBM network analysis, validation of a persistent IBM rollback artifact, clean container validation, and a complete online advisory audit. Any newly designed IBM or T-Finance improvements should use development protocols or independently established holdouts. [Phase 2 status](PROJECT_STATUS.md)
