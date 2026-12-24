# Project plan and status

## Development milestones

1. Audit environment and establish a local package with CLI, registries, and hardware profiles.
2. Verify and acquire Elliptic. Validate immutable raw CSVs, record file hashes and coverage, then construct distinct prospective and benchmark graph views.
3. Train fixed classical and anomaly baselines. Save run manifests, evaluation outputs, and trusted local model artifacts.
4. Train static PyG and snapshot-temporal models. Compare matched splits before extending to pretraining, fusion, calibration, and explanation faithfulness.
5. Run prequential delayed-label comparisons. Record drift indicators, candidate metrics, decisions, and rollback versions.
6. Validate optional dataset adapters against permitted releases. Keep them outside the critical path.
7. Serve trusted artifacts through bounded investigation APIs. Connect local replay, feedback, and the investigation console.
8. Run matched research comparisons and ablations. Measure resource costs and verify deployment and publication readiness.

## Initial Elliptic milestones

| Stage | Status | Evidence or remaining acceptance work |
|---|---|---|
| 0 Environment | VALIDATED | PyTorch 2.9.1+cu126 CPU and CUDA tensor computations passed on the RTX 4050. |
| 1 Scaffold | VALIDATED | Editable install succeeded and the installed CLI responds. |
| 2 Data acquisition | VALIDATED | User-provided Kaggle archive preserved. Three members passed CRC32 and per-CSV SHA-256 checks. Counts and labels reconcile with the paper. |
| 3 Preprocessing and graph | VALIDATED | Both Parquet views built from 203,769 real nodes and 234,355 directed edges. Cutoffs and real checkpoint future-perturbation check passed. |
| 4 Classical baselines | VALIDATED | Logistic Regression, Random Forest, MLP, and Isolation Forest completed three real seeds per protocol. XGBoost verified CUDA fitting for six real runs. |
| 5 Static GNN | VALIDATED | CUDA PyG GCN, GraphSAGE, and GAT completed real chronological prospective runs and saved checkpoints for three seeds each. |
| 6 Temporal GNN | VALIDATED | CUDA PyG temporal models completed three real prospective seeds, and future perturbation left observable checkpoint scores exactly unchanged. |
| 7 Anomaly and self-supervision | VALIDATED | Real Isolation Forest and CUDA autoencoder scores evaluated. Train-only masked feature reconstruction completed a six-fit limited-label validation study. |
| 8 Fusion | VALIDATED | CUDA feature/graph/history fusion and the novelty-feature branch completed the matched held-out comparison. |
| 9 Uncertainty and explanation | VALIDATED | Real checkpoint Platt probabilities, entropy, and graph attributions served. Joint edge perturbation completed over 16 validation nodes. |
| 10 Drift and continual learning | VALIDATED | Historical holdout results preserved. New development-only frozen, periodic, drift, replay, and ungated controls completed under simulated delayed labels. |
| 11 Advanced datasets | IMPLEMENTED | Elliptic++, IBM AML and DGraph-Fin adapters passed fixture checks. Independent evaluation accepts IBM AML and DGraph-Fin. Published external files are unavailable for real validation. |
| 12 API and inference | VALIDATED | Trained real GCN serves bounded CSV scoring and case export. IBM AML validation and staging are supported. Fixture integration covers authorization, review persistence and input bounds. |
| 13 Replay | VALIDATED | Real replay reached snapshot 49 with 80,482 predictions and 18,712 revealed labels. Idempotence is covered by fixture tests. |
| 14 Dashboard | VALIDATED | Production build and batch browser workflow passed against the real Elliptic checkpoint. Data staging and investigation export are available in the console. |
| 15 Research validation | VALIDATED | Historical 66 primary and 18 ablation fits are frozen. Nine new temporal fits and rolling calibration used steps 1–34 only. Independent released-data validation awaits authorized input files. |
| 16 Optimization | VALIDATED | Real CPU/GPU runtime, RSS and allocator peaks recorded. Incoming-edge cap retained 195,672 edges. Same-checkpoint CPU/CUDA predictions passed parity across all 203,769 records. |
| 17 Security and quality | IMPLEMENTED | 38 tests passed. API authorization, malformed upload, CSV row limits, report export, archive preservation, and model holdout controls tested. Registry access blocked the local advisory audit. |
| 18 Deployment | BLOCKED | Compose validated and the hosted checkpoint-backed container smoke is configured. Docker Desktop cannot open a Linux engine pipe on the current Windows host, which lacks WSL. |
| 19 Release readiness | IMPLEMENTED | Local Elliptic runbook, artifact links, model card, research report, and release evidence updated. Container execution, external dependency advisories, and publication review remain open. |

[Environment](environment.md) · [Experiment evidence](../research/experiment_runs.md) · [Research protocol](../research/protocol.md)

See the [real Elliptic results](../research/elliptic/results.md), [data validation report](../audits/dataset_validation.md), and [local reproduction runbook](../research/elliptic/runbook.md).

## Interim Phase 2 tracker

| Stage | Status | Evidence or remaining gate |
|---|---|---|
| 1. Discovery and acquisition | VALIDATED / BLOCKED | IBM AML, T-Finance and T-Social acquired and validated. Elliptic++ actual CSV payloads and DGraph-Fin remain externally blocked. |
| 2. Graph construction | VALIDATED / BLOCKED | Directional IBM account-event graph and pinned static graph views validated. Elliptic++ real heterogeneous and DGraph-Fin release verification pending. |
| 3. Training and benchmarking | VALIDATED / EXPERIMENT_PENDING | Real IBM, T-Finance and T-Social baseline artifacts. T-Social graph training and unavailable release training remain pending. |
| 4. Research improvements | VALIDATED | Historical Elliptic freeze and validation decisions rechecked. IBM account-feature and event-history studies and T-Finance fanout ablation recorded. |
| 5. Continual learning | VALIDATED / EXPERIMENT_PENDING | All four IBM strategies completed across 11 delayed-label windows. Persistent IBM candidate rollback remains pending. |
| 6. Research evaluation | VALIDATED | Artifact-backed tables, curves, calibration, confusion matrices and per-window replay records. Additional temporal generalization experiments remain research extensions. |
| 7. GPU optimization | VALIDATED / EXPERIMENT_PENDING | RTX training, bounded sampling, memory maps and saved epoch checkpoints. AMP parity and OOM recovery were outside measured scope. |
| 8. Frontend | VALIDATED | CSV and Parquet schema validation, two IBM checkpoint choices, batch progress, filters, review, CSV/PDF, multi-benchmark views, and bounded IBM account graphs for flagged cases. |
| 9. Testing and security | VALIDATED / BLOCKED | 44 native tests passed. Browser checks passed at desktop and 390 px, including IBM case graph. Model parity and artifact checks passed. External advisory services are blocked in the sandbox. |
| 10. Docker | BLOCKED | Compose syntax passed; Windows engine is unavailable and WSL is absent. |
| 11. Research documentation | VALIDATED | Phase 2 results and limitations recorded in the research, dataset and performance reports. |
| 12. GitHub readiness | BLOCKED | Advisory scan and Docker execution remain release gates. See the [readiness report](../audits/release_readiness.md). |

[Phase 2 research report](../research/report.md) · Experiment artifacts (local `results/phase2-final/`) · [Dataset manifest](../audits/datasets/phase2_manifest.json)

## Final release work

| Scope | Status | Evidence |
|---|---|---|
| Elliptic++ acquisition, validation and graph processing | VALIDATED | Nine publisher hash matches, exact Elliptic lineage audit, typed PyG snapshot and chronological wallet splits. |
| Elliptic++ model comparisons | VALIDATED | Nine runs, three seeds per graph model, four model families and naive baseline. |
| IBM persistent model rollback | VALIDATED | Real delayed-label candidate promoted and previous model restored in a new process with bit-exact predictions. |
| T-Social GPU experiment | VALIDATED | Single-seed GraphSAGE pilot on the full static split. |
| Elliptic++ dashboard | VALIDATED | Four model exports, wallet lookup and bounded observed context. Desktop and 390 px Chromium verified against real trained artifacts. |
| DGraph-Fin | EXTERNALLY_BLOCKED | Release files remain unavailable. |
| Docker runtime | EXTERNALLY_BLOCKED | No engine. Authorized WSL elevation request was rejected by the sandbox. Compose config passed. |
| Dependency advisory audit | EXTERNALLY_BLOCKED | npm advisory endpoint inaccessible, Python advisory tooling could not be installed from the configured index. |

The official transaction and wallet data and all derived record artifacts remain local. [Release readiness](../audits/release_readiness.md)

## Continuing research

Phase 2 complete-data runs keep separate output roots and preserve the frozen Elliptic test set. Future IBM AML and T-Finance experiments should use development windows or independently established holdouts. Broader IBM network analysis and additional T-Social seeds remain extensions. [Experiment protocol](../research/protocol.md)
