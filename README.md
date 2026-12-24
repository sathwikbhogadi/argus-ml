<h1 align="center">ARGUS</h1>
<p align="center">
  <strong>Adaptive Temporal Graph Intelligence for Financial Crime Detection</strong><br>
  <em>See beyond the transaction.</em>
</p>
<p align="center">
  <a href="https://www.python.org/downloads/"><img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-models-EE4C2C"></a>
  <a href="https://github.com/sathwikbhogadi/argus-ml/actions/workflows/ci.yml"><img alt="ARGUS fixture checks" src="https://github.com/sathwikbhogadi/argus-ml/actions/workflows/ci.yml/badge.svg"></a>
</p>

<p align="center">
  <img src="docs/development/screenshots/fixture-overview.png" alt="ARGUS investigation dashboard with transaction trends, screening outcomes, a review queue, and model evaluation" width="1000"><br>
  <em>The local investigation console running on the synthetic quick-start fixture.</em>
</p>

## Overview

ARGUS is a **v0.1.0-alpha research preview** for studying how graph structure, time, and delayed labels affect financial risk screening. It pairs a reproducible experiment pipeline with a local console for exploring transaction neighborhoods, reviewing wallet and transaction scores, and inspecting recorded model evidence.

Use it to compare methods on chronological holdouts, prototype human review workflows for transaction alerts, or study how drift and delayed feedback affect a model over time. Model scores support investigation and cannot establish criminal activity.

## System architecture

```mermaid
flowchart TB
    subgraph Research["Research pipeline"]
        direction LR
        Data["Publisher data or fixture"] --> Graph["Validated snapshots and event graphs"]
        Graph --> Fit["Training and held-out evaluation"]
        Fit --> Runs["Checkpoints and metrics"]
    end
    subgraph Investigation["Local investigation"]
        direction LR
        API["FastAPI scoring and evidence"] --> Console["React console"]
        Console --> Review[("SQLite review state")]
    end
    Research --> Investigation
```

[Architecture and dataset-specific data flows](docs/development/architecture.md)

## Machine learning capabilities

- **Benchmarking** with classical classifiers, anomaly baselines, static GCN, GraphSAGE and GAT, and temporal graph or event-history models.
- **Observation-time evaluation** with chronological splits, bounded graph neighborhoods, leakage checks, and a frozen Elliptic holdout.
- **Model evidence** through calibration, predictive entropy, and feature or edge sensitivity where supported.
- **Delayed-feedback experiments** with drift monitoring, frozen and adaptive policies, replay, promotion gates, and persistent IBM AML rollback.

## Selected benchmark results

Held-out average precision (AP). Each row retains its own label, feature, and split protocol.

| Frozen Elliptic transaction protocol | Selected test AP |
|---|---|
| Strict prospective | Logistic regression **0.0912**, GCN 0.0770, temporal GNN 0.0603 |
| Retrospective, wider release features | XGBoost **0.8086** |

| Additional dataset and evaluation | Selected test AP |
|---|---|
| IBM AML HI-Small, chronological simulated transactions | History MLP **0.01383**, XGBoost 0.01352, prevalence 0.00177 |
| T-Finance, static account anomalies | XGBoost **0.82505**, GAT 0.81834 |
| T-Social, static node anomalies | GraphSAGE **0.17690** (one seed), logistic regression 0.07283 |
| Elliptic++, chronological wallet observations | Temporal GraphSAGE **0.55557**, static relational GraphSAGE 0.55062 |

Values are means where multiple seeds were run. The strict Elliptic logistic baseline outranked both graph variants shown, and the small Elliptic++ temporal gain should be read alongside its seed spread. [Elliptic results](docs/research/elliptic/results.md) · [Aggregate results](docs/research/benchmark_summary.json)

## Datasets

| Dataset | Task evaluated |
|---|---|
| Elliptic | Transaction classification on directed Bitcoin payment snapshots |
| Elliptic++ | Wallet classification with an observation cutoff on a graph that shares Elliptic transactions |
| IBM AML HI-Small | Chronological classification of simulated transaction edges |
| T-Finance | Static financial account anomaly classification |
| T-Social | Static social-network anomaly classification and graph sampling |

The DGraph-Fin adapter has synthetic test coverage. Obtain publisher data separately under its terms. The synthetic quick-start requires no publisher downloads. [Dataset access, provenance, and licensing](docs/research/datasets.md)

## Technology stack

- **ML and data** · Python 3.11, PyTorch, PyTorch Geometric, scikit-learn, XGBoost, NumPy, and PyArrow
- **Investigation console** · FastAPI, React, TypeScript, Vite, and SQLite

## Quick start

Use CPython 3.11 and Node.js 24. From the repository root in PowerShell, install the CPU dependencies and start the API with a freshly trained synthetic fixture.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -e '.[core,graph,api,dev]'
& $python -m scripts.smoke_release
$fixture = Get-Content artifacts/alpha-fixture/server.json | ConvertFrom-Json
$env:ARGUS_RUN = $fixture.run
$env:ARGUS_TRUST_LOCAL_PICKLE = '1'
& $python -m argus.cli serve
```

The pickle opt-in applies to the checkpoint generated by this local fixture. In a second terminal, build and start the console. Use `npm.cmd` in PowerShell.

```bash
npm --prefix frontend ci --no-audit --no-fund
npm --prefix frontend run build
npm --prefix frontend run preview -- --port 4173
```

Open [localhost:4173](http://127.0.0.1:4173). [Bash setup, optional console panels, and verification commands](docs/development/quickstart.md)

## Repository structure

```text
argus/          Data adapters, graph construction, training, and evaluation
api/            FastAPI scoring and investigation endpoints
frontend/       React investigation console
configs/        Reproducible experiment configurations
scripts/        Dataset, benchmark, and release tooling
tests/          Unit, integration, leakage, and model tests
docs/
  research/     Protocols, results, and reproduction guides
  audits/       Dataset validation, privacy, leakage, and release evidence
  development/  Architecture, setup, and project status
```

## Research documentation

[Documentation index](docs/README.md) · [Research report](docs/research/report.md) · [Reproduction guide](docs/research/reproduction.md) · [Model card](docs/research/model_card.md) · [Release manifest](RELEASE_MANIFEST.json)

## Known limitations

- Results apply to their recorded tasks and splits. Elliptic++ shares the Elliptic transaction graph, and IBM AML uses simulated labels.
- The console is a loopback research application. Its scores require human interpretation.
- Docker runtime validation, the current online dependency vulnerability audit, and real DGraph-Fin validation remain outstanding.

[Ethics and limitations](docs/research/ethics_and_limitations.md) · [Security](SECURITY.md) · [Release audit](docs/audits/release_readiness.md)

## License and citation

ARGUS code is licensed under [MIT](LICENSE). Publisher datasets retain their own terms. Cite this research preview using [CITATION.cff](CITATION.cff).
