#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variant="${1:-cpu}"
case "$variant" in cpu|cu126) ;; *) printf 'Use cpu or cu126\n' >&2; exit 2 ;; esac
python3.11 -m venv .venv
.venv/bin/python -m pip install torch==2.9.1 --index-url "https://download.pytorch.org/whl/$variant"
.venv/bin/python -m pip install -e '.[core,graph,api,dev]'
