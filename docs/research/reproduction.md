# Reproduce the research runs

The command blocks here require local, authorized publisher inputs or existing experiment artifacts. They were used during the named research phases. Run commands from the repository root and use separate output directories for repeats. The acquisition and validation scripts write working records to the ignored `datasets/metadata/` directory. Published records are kept under [dataset audit snapshots](../audits/dataset_validation.md). Start from the [fixture quickstart](../../README.md) for a fresh checkout.

## Use the real Elliptic release

Review the publisher's current terms. Download from Kaggle through its official access flow. Extract `elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, and `elliptic_txs_edgelist.csv` directly into `datasets/raw/elliptic`. Keep the release archive immutable and record the displayed provider version. [Official Elliptic distribution](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) · [Dataset guide](datasets.md)

```bash
python -m argus.cli data validate --dataset elliptic --provider-version VERSION --output artifacts/elliptic_manifest.json
python -m argus.cli graph build --dataset elliptic
python -m argus.cli train --config configs/experiments/baseline.toml
```

The prospective baseline scores validation only. Elliptic snapshots 35–49 are frozen and new final scoring is blocked in the CLI. [Temporal leakage audit](../audits/temporal_leakage.md) · [Research follow-up and model-selection audit](elliptic/development_findings.md) · [Advanced adapters and independent validation](independent_validation.md)

In the console, use **Data and batches** to import an IBM AML CSV for local schema validation or score up to 500 known transaction IDs from one CSV. Use **Investigation queue** to inspect or export a case with its prediction, model evidence, and review history. When an API token is configured, enter it on **System status** for the current page session.

## Deployment and publication

The Docker Compose configuration is for local research. Its syntax passed validation and container execution is pending a running Docker daemon. See [Security](../../SECURITY.md), [License](../../LICENSE), [Data privacy](../audits/data_privacy.md), and [Publication readiness](../audits/release_readiness.md).

## Phase 2 multi-dataset research

The Phase 2 benchmarks cover simulated IBM AML transactions, static T-Finance and T-Social node anomaly labels, and Elliptic++ wallets. Start with the [final research report](report.md), [dataset manifest](../audits/datasets/phase2_manifest.json), and [performance report](performance.md). Keep input releases, per-record results and checkpoint artifacts local. The original Elliptic benchmark is frozen.

From the project root with the locally validated releases, run the following in PowerShell. Use sequential GPU commands on the RTX 4050.

```powershell
$argusPython = '.\.venv\Scripts\python.exe'
& $argusPython -m pip install -e '.[core,api,graph,research]'
& $argusPython scripts/acquire_phase2.py ibm-aml
& $argusPython scripts/acquire_phase2.py tfinance
& $argusPython scripts/acquire_phase2.py tsocial
& $argusPython -m scripts.prepare_ibm_phase2 datasets/raw/ibm-aml/HI-Small_Trans.csv datasets/processed/ibm-hi-small-phase2
& $argusPython -m scripts.benchmark_ibm_phase2 --models constant logistic-local logistic mlp-local mlp autoencoder forest isolation
& $argusPython -m scripts.build_ibm_event_history
& $argusPython -m scripts.benchmark_ibm_phase2 --models event-gru
& $argusPython -m scripts.benchmark_t_graph_phase2 --models constant logistic forest isolation autoencoder mlp gcn sage gat
& $argusPython -m scripts.benchmark_t_graph_phase2 --models sage --fanout 5
& $argusPython -m scripts.benchmark_t_graph_phase2 --dataset tsocial --models constant logistic
& $argusPython -m scripts.profile_tsocial_sampling
& $argusPython -m scripts.adapt_ibm_phase2
& $argusPython -m scripts.fuse_ibm_phase2
& $argusPython -m scripts.report_phase2 --target results/phase2-final
& $argusPython -m scripts.export_ibm_models
```

Use the same module commands on Linux with your virtual environment's Python. GPU commands require a CUDA-enabled PyTorch build. The XGBoost commands use a Python environment with the GPU-enabled `boost` dependency and pass `--models xgboost` to either benchmark module. The local runs used installed XGBoost 3.3.0 on Python 3.13 for that purpose. Supply a new output path when reproducing a completed study. Benchmark group paths keep model and seed checkpoints separate.

### Batch investigation console

Start the API by following the [native Elliptic runbook](elliptic/runbook.md). For the built frontend, use `npm --prefix frontend run build`, then `npm --prefix frontend run preview -- --port 4173` and open `http://127.0.0.1:4173`. The Data and batches page supports validated IBM transaction CSV and Parquet. Parquet uses the canonical Arrow columns in the [IBM adapter](../../argus/data/adapters/ibm_aml.py), with timezone-naive timestamps and an 8-bit integer label column. Select a validated upload and one of the available logistic checkpoints, then analyze the dataset. The queue shows up to 100 highest flagged rows. Open a flagged row to inspect its additive model evidence and bounded account graph. CSV exports cover the whole scored upload and PDF exports include a bounded summary. Access remains local.

The browser and native API can run independently of Docker. Docker validation requires a reachable engine before running `docker compose up --build --wait`. The Compose listener is bound to loopback.

## Elliptic++ wallet models and final verification

From a workspace with the exact official archive and the CUDA-enabled research environment, run the following from the repository root. Use new run paths to repeat completed experiments.

```powershell
$argusPython = '.\.venv\Scripts\python.exe'
$argusZip = Get-ChildItem -LiteralPath "$env:USERPROFILE\Downloads" -Filter 'Elliptic++ Dataset-*.zip' | Select-Object -First 1
& $argusPython -m scripts.acquire_elliptic_plus $argusZip.FullName
& $argusPython -m scripts.build_elliptic_plus
& $argusPython -m scripts.benchmark_elliptic_plus
& $argusPython -m scripts.export_elliptic_plus
& $argusPython -m scripts.benchmark_t_graph_phase2 --dataset tsocial --models sage --seeds 17 --fanout 5
& $argusPython -m scripts.verify_ibm_rollback verify results/ibm-rollback-validation
& $argusPython -m scripts.report_phase2 --target results/phase2-release
```

The console's **Entity analysis** page selects an Elliptic++ wallet model and looks up recorded held-out observations. It displays probability, entropy, evaluation snapshot and bounded observed transactions. Start the API and preview server using the native instructions above. The models and investigation index are local derived artifacts and are ignored by Git.

The Windows host still requires a reachable Docker Desktop Linux engine for container verification. The sandbox rejected the approved WSL elevation request before execution. Container health is documented in the [release audit](../audits/release_readiness.md).
