#!/usr/bin/env bash
# bootstrap.sh — Diana 3.0 standalone bring-up
# Encodes the install order that makes "pip install -e ." actually work:
#   1. pytest from PyPI (the PyTorch CPU index does NOT carry it)
#   2. torch from the PyTorch CPU index (avoids the multi-GB CUDA wheel;
#      skip this line on a CUDA machine and let step 3 pull the GPU build)
#   3. editable install — resolves numpy/xlstm/pyro-ppl from PyPI,
#      sees torch already satisfied
# Usage:  bash bootstrap.sh           # creates .venv, installs, runs suite
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! "$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
    echo "ERROR: Python >= 3.12 required (found: $("$PYTHON_BIN" --version 2>&1))" >&2
    exit 1
fi

echo "==> Creating venv (.venv)"
"$PYTHON_BIN" -m venv .venv
PIP=".venv/bin/pip"
PY=".venv/bin/python"

echo "==> 1/3 pytest (PyPI)"
"$PIP" install -q pytest

if [ "${DIANA_CUDA:-0}" = "1" ]; then
    echo "==> 2/3 torch (CUDA build requested via DIANA_CUDA=1 — deferring to step 3)"
else
    echo "==> 2/3 torch (CPU wheel from download.pytorch.org/whl/cpu)"
    "$PIP" install -q torch --index-url https://download.pytorch.org/whl/cpu
fi

echo "==> 3/3 editable install (numpy, xlstm, pyro-ppl; torch satisfied)"
"$PIP" install -q -e .

echo "==> Suite"
"$PY" -m pytest tests/ -q
echo "==> Done. REPL:  .venv/bin/python diana_cli.py"
