# Reproduce the Elliptic research run

Use the validated local release and [data manifest](../../audits/datasets/elliptic_manifest.json). The archive extraction verified CRC32 and preserved the original ZIP. Keep the original publisher release and generated artifacts local.

## Environment and development jobs

Use the Windows Python 3.11 ARGUS environment for sklearn and PyG. The original final-run configurations and metrics are preserved under the [frozen holdout record](development_findings.md). New training and evaluation is limited to development snapshots. Run GPU jobs serially on the laptop.

```powershell
$argusPython = '.\.venv\Scripts\python.exe'
& $argusPython -m argus.cli doctor
& $argusPython -m scripts.elliptic_development --output artifacts/elliptic-rolling-development-repeat.json
& $argusPython -m scripts.elliptic_temporal_development --output artifacts/elliptic-temporal-development-repeat.json
& $argusPython -m argus.cli adapt --config configs/experiments/baseline.toml --delay 2 --periodicity 2 --development
& $argusPython -m scripts.audit_elliptic_selection --output artifacts/elliptic-selection-audit-repeat.json
```

Linux uses the same Python invocations with environment-specific executable paths. The methodology and configuration of the historical holdout are documented in [the experiment protocol](../protocol.md). Use a new output path for each audit or study.

## Console

The initial active model is the predetermined seed-17 prospective GCN from the frozen plan. Processed results are loaded locally without a Joblib trust opt-in for this Torch state dictionary.

```powershell
$env:ARGUS_RUN = 'results/20261222T101655-35a82a8dbd-09f00bac'
$env:ARGUS_DB = 'artifacts/console-elliptic.sqlite'
$env:ARGUS_DRIFT_EVENTS = 'results/adapt-20261222T102020-9d4382c3/drift_events.json'
.\.venv\Scripts\python.exe -m argus.cli serve
```

Set `ARGUS_BENCHMARK` to `results/elliptic-research-8bdd7264/summary.json` and `ARGUS_BENCHMARK_RETROSPECTIVE` to `results/elliptic-research-8bdd7264/retrospective.json` to see the completed comparisons in Model Lab. Frontend commands are in [README.md](../../../README.md). Store real-data browser captures in `artifacts/`. The browser check can inspect the real UI with `ARGUS_EXPECT_REAL=1` without writing reviews. The separate fixture browser check exercises review persistence.

## Audit artifacts

- [Acquisition and data validation](../../audits/dataset_validation.md).
- [Temporal checks and data observability](../../audits/temporal_leakage.md).
- [Experiment report](../experiment_runs.md) for run directories, estimates, and limitations.
- Real GCN precision–recall and calibration plot (local `artifacts/elliptic_gcn_holdout.png`).
- Validation graph perturbation results (local `artifacts/elliptic_graph_faithfulness.json`).
