"""ARGUS command-line entry point."""

import argparse
import json
import logging
import sys
from pathlib import Path

from argus.config import Experiment
from argus.data.adapters import TASKS
from argus.doctor import accepted, inspect

LOGGER = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="argus")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor")
    doctor.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    data = commands.add_parser("data").add_subparsers(dest="action", required=True)
    graph = commands.add_parser("graph").add_subparsers(dest="action", required=True)
    for parent, action in [(data, "validate"), (data, "preprocess"), (graph, "build")]:
        node = parent.add_parser(action)
        node.add_argument("--dataset", choices=list(TASKS) if action == "validate" else ["elliptic"],
                          default="elliptic")
        node.add_argument("--raw", type=Path)
        if action == "validate":
            node.add_argument("--compare-elliptic", type=Path)
        node.add_argument("--fixture", action="store_true")
        node.add_argument("--provider-version")
        node.add_argument("--output", type=Path)
        node.add_argument("--protocol", choices=["prospective", "benchmark"], default="prospective")
    fixture = data.add_parser("fixture")
    fixture.add_argument("--output", required=True, type=Path)
    train = commands.add_parser("train")
    train.add_argument("--config", required=True, type=Path)
    train.add_argument("--final", action="store_true", help="Score the held-out classified population")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--run-id", required=True)
    evaluate.add_argument("--results", type=Path, default=Path("results"))
    benchmark = commands.add_parser("benchmark")
    benchmark.add_argument("--config", required=True, type=Path)
    benchmark.add_argument("--final", action="store_true")
    adapt = commands.add_parser("adapt")
    adapt.add_argument("--config", required=True, type=Path)
    adapt.add_argument("--delay", type=int, default=2)
    adapt.add_argument("--periodicity", type=int, default=3)
    adapt.add_argument("--development", action="store_true", help="Use only Elliptic steps 1–34")
    independent = commands.add_parser("independent")
    independent.add_argument("--dataset", choices=["ibm-aml", "dgraph-fin"], required=True)
    independent.add_argument("--raw", required=True, type=Path)
    independent.add_argument("--output", required=True, type=Path)
    independent.add_argument("--fixture", action="store_true")
    for command in ("replay", "explain"):
        action = commands.add_parser(command)
        action.add_argument("--run", type=Path, required=True)
        action.add_argument("--trust-local-pickle", action="store_true")
        if command == "replay":
            action.add_argument("--output", type=Path, required=True)
            action.add_argument("--delay", type=int, default=2)
            action.add_argument("--rate", type=float, default=0)
        else:
            action.add_argument("--entity", type=int, required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        return _run(args)
    except (OSError, RuntimeError, TypeError, ValueError, ImportError) as error:
        LOGGER.error("%s", error)
        return 1


def _run(args: argparse.Namespace) -> int:
    if args.command == "doctor":
        report = inspect()
        print(json.dumps(report, indent=2))
        if args.device == "auto":
            return 0 if accepted(report) else 1
        return 0 if report[f"torch_{args.device}"] == "passed" else 1
    if args.command in {"data", "graph"}:
        from argus.data.adapters.elliptic import load, write_processed
        from argus.data.fixtures import generate
        from argus.utils import json_write

        if args.action == "fixture":
            generate(args.output)
            print(args.output)
            return 0
        if args.action == "validate" and args.dataset != "elliptic":
            if args.raw is None:
                raise ValueError("Supply --raw with the release path")
            from argus.data.adapters import dgraph_fin, elliptic_plus, ibm_aml

            if args.dataset == "elliptic-plus":
                _, manifest = elliptic_plus.load(args.raw, elliptic_root=args.compare_elliptic)
            else:
                adapter = ibm_aml if args.dataset == "ibm-aml" else dgraph_fin
                _, manifest = adapter.load(args.raw)
            if args.output:
                json_write(args.output, manifest)
            print(json.dumps(manifest, indent=2))
            return 0
        dataset = load(args.raw or Path("datasets/raw/elliptic"), fixture=args.fixture,
                       provider_version=args.provider_version)
        if args.action == "validate":
            if args.output:
                json_write(args.output, dataset.manifest)
            print(json.dumps(dataset.manifest, indent=2))
        else:
            output = args.output or (
                Path("datasets/processed/elliptic") / dataset.manifest["version"] / args.protocol
            )
            write_processed(dataset, output, args.protocol)
            print(output)
    elif args.command == "train":
        from argus.training import train

        print(train(Experiment.read(args.config), final=args.final))
    elif args.command == "evaluate":
        if not args.run_id or any(
            not (char.isascii() and (char.isalnum() or char == "-")) for char in args.run_id
        ):
            raise ValueError("Invalid run identifier")
        print((args.results / args.run_id / "metrics.json").read_text(encoding="utf-8"))
    elif args.command == "benchmark":
        from argus.benchmark import benchmark
        from argus.inference import document

        output = benchmark(args.config, final=args.final)
        print(output)
        if document(output / "summary.json")["failed"]:
            return 1
    elif args.command == "adapt":
        from argus.continual import adapt

        print(adapt(Experiment.read(args.config), delay=args.delay, periodicity=args.periodicity,
                    development=args.development))
    elif args.command == "independent":
        from argus.independent import run

        run(args.dataset, args.raw, args.output, fixture=args.fixture)
        print(args.output)
    elif args.command in {"replay", "explain"}:
        from argus.inference import Run

        run = Run(args.run, trust_local_pickle=args.trust_local_pickle)
        if args.command == "replay":
            from argus.streaming import replay

            result = replay(run, args.output, delay=args.delay, rate=args.rate)
        else:
            result = run.explain(args.entity)
        print(json.dumps(result, indent=2))
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("api.main:app", host="127.0.0.1", port=args.port, access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
