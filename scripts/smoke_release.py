"""Exercise the data, fit, replay, and evidence CLI using only a generated fixture."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def cli(*args: str | Path) -> str:
    proc = subprocess.run([sys.executable, "-m", "argus.cli", *map(str, args)],
                          text=True, stdout=subprocess.PIPE, check=True)
    print(f"{' '.join(map(str, args[:2]))} passed", flush=True)
    return proc.stdout.strip().splitlines()[-1]


def smoke(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    raw, runs = output / "raw", output / "runs"
    cli("doctor", "--device", "cpu")
    cli("data", "fixture", "--output", raw)
    cli("data", "validate", "--raw", raw, "--fixture")
    cli("data", "preprocess", "--raw", raw, "--fixture", "--output", output / "processed")
    cli("graph", "build", "--raw", raw, "--fixture", "--output", output / "graph")
    common = f"raw = {json.dumps(raw.as_posix())}\nresults = {json.dumps(runs.as_posix())}\nfixture = true\n"
    config = output / "logistic.toml"
    config.write_text(common + 'model = "logistic"\n', encoding="utf-8")
    graph = output / "gcn.toml"
    graph.write_text(common + 'model = "gcn"\nepochs = 2\n', encoding="utf-8")
    matrix = output / "benchmark.toml"
    matrix.write_text("[experiment]\n" + common + '\n[matrix]\nmodels = ["logistic", "random_forest"]\n'
                      "seeds = [17, 31, 47]\n", encoding="utf-8")
    run = Path(cli("train", "--config", config, "--final"))
    graph_run = Path(cli("train", "--config", graph, "--final"))
    cli("evaluate", "--run-id", run.name, "--results", runs)
    cli("explain", "--run", run, "--entity", "3501", "--trust-local-pickle")
    cli("replay", "--run", run, "--trust-local-pickle", "--output", output / "replay.sqlite")
    benchmark = Path(cli("benchmark", "--config", matrix, "--final"))
    adapt = Path(cli("adapt", "--config", config, "--delay", "2", "--periodicity", "2"))
    result = {"run": str(run), "gcn_run": str(graph_run), "benchmark": str(benchmark / "summary.json"),
              "drift": str(adapt / "drift_events.json"), "source": "synthetic fixture"}
    for key in ("run", "gcn_run", "benchmark", "drift"):
        if not Path(result[key]).exists():
            raise FileNotFoundError(result[key])
    (output / "server.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/alpha-fixture"))
    args = parser.parse_args()
    print(json.dumps(smoke(args.output), indent=2))
