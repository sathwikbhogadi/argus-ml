import argparse
import json
from pathlib import Path

from argus.data.adapters.t_graph import load

parser = argparse.ArgumentParser()
parser.add_argument("dataset", choices=["tfinance", "tsocial"])
args = parser.parse_args()
_, manifest = load(Path("datasets/raw")/args.dataset/args.dataset, args.dataset)
output = Path("datasets/metadata")/f"{args.dataset}-validation.json"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps(manifest))
