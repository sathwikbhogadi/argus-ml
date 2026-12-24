# Synthetic console quick-start

Use CPython 3.11 and Node.js 24. Run each command from the repository root. This workflow generates a synthetic graph, fits classical and graph models, and exercises validation, scoring, evidence, replay, benchmarking, and adaptation. Use a fresh output directory whenever you repeat the smoke test.

## PowerShell

```powershell
python -m venv .venv
$argusPython = '.\.venv\Scripts\python.exe'
& $argusPython -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
& $argusPython -m pip install -e '.[core,graph,api,dev]'
& $argusPython -m scripts.smoke_release --output artifacts/alpha-fixture
$argusFixture = Get-Content artifacts/alpha-fixture/server.json | ConvertFrom-Json
$env:ARGUS_RUN = $argusFixture.run
$env:ARGUS_BENCHMARK = $argusFixture.benchmark
$env:ARGUS_DRIFT_EVENTS = $argusFixture.drift
$env:ARGUS_TRUST_LOCAL_PICKLE = '1'
& $argusPython -m argus.cli serve
```

## Bash

```bash
bash scripts/install.sh cpu
.venv/bin/python -m scripts.smoke_release --output artifacts/alpha-fixture
export ARGUS_RUN="$(.venv/bin/python -c 'import json; print(json.load(open("artifacts/alpha-fixture/server.json"))["run"])')"
export ARGUS_BENCHMARK="$(.venv/bin/python -c 'import json; print(json.load(open("artifacts/alpha-fixture/server.json"))["benchmark"])')"
export ARGUS_DRIFT_EVENTS="$(.venv/bin/python -c 'import json; print(json.load(open("artifacts/alpha-fixture/server.json"))["drift"])')"
export ARGUS_TRUST_LOCAL_PICKLE=1
.venv/bin/python -m argus.cli serve
```

Benchmark and drift environment variables are optional. The pickle opt-in trusts the locally generated synthetic checkpoint. Select a compatible CUDA wheel for GPU experiments. [PyTorch wheel compatibility](https://pytorch.org/get-started/previous-versions/)

## Console and verification

In a second terminal, build and preview the console. Use `npm.cmd` in PowerShell.

```bash
npm --prefix frontend ci --no-audit --no-fund
npm --prefix frontend run build
npm --prefix frontend run preview -- --port 4173
```

Open [localhost:4173](http://127.0.0.1:4173). The console uses the API at loopback port 8000. If the server has a local API token configured, enter it on **System status**.

Use the same Python environment for tests. On PowerShell, run `& $argusPython -m pytest -q --basetemp artifacts/alpha-pytest`. On Bash, run `.venv/bin/python -m pytest -q --basetemp artifacts/alpha-pytest`.

[Research reproduction with publisher datasets](../research/reproduction.md) · [Documentation index](../README.md)
