#!/bin/bash
# One-time setup on the ARC login node: a Python 3.11 environment and the models (about 65 GB in total).
#   bash slurm/setup_arc.sh
# Creates its own environment and leaves any existing one alone. Safe to rerun after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${MMIO_VENV:-$HOME/mmio-theatre-env}"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x "$VENV/bin/python" ] || uv venv --python 3.11 "$VENV"
uv pip install --python "$VENV/bin/python" -r requirements-arc.txt
"$VENV/bin/python" fetch_models.py
"$VENV/bin/python" fetch_models.py --check
