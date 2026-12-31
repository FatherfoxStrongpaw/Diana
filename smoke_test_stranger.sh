#!/usr/bin/env bash
# smoke_test_stranger.sh — "the stranger's first five minutes"
# Simulates a fresh download on an unknown machine: clean local clone,
# clean venv, documented install order, suite, CLI, adapter, ledger.
# Run from a checkout of this repo. Local clone only — nothing pushes.
#
#   bash smoke_test_stranger.sh
#
# Exit 0 iff every check passes.
set -u
SRC="$(cd "$(dirname "$0")" && pwd)"
WORK="${SMOKE_WORKDIR:-/tmp/opencode/diana_stranger}"
PYBIN="${PYTHON_BIN:-python3}"

pass=0; fail=0
check() {
  if [ "$2" -eq 0 ]; then echo "PASS  $1"; pass=$((pass+1))
  else echo "FAIL  $1"; fail=$((fail+1)); AUTOPSY=1; fi
}
# On the first failure, print an autopsy so a red CI run is diagnosable
# from the log alone (learned 12-31: a guard that fails silently on a
# stranger's runner is undiagnosable without repo-admin log access).
autopsy() {
  [ "${AUTOPSY:-0}" -eq 1 ] || return 0
  echo "== AUTOPSY =="
  [ -n "${PY:-}" ] && echo "python: $($PY --version 2>&1)"
  [ -n "${PYOUT:-}" ] && [ -f "$PYOUT" ] && { echo "-- pytest tail --"; tail -30 "$PYOUT"; }
  if [ -n "${WORK:-}" ] && [ -f "$WORK/adapter.out" ]; then
    echo "-- adapter errors --"
    grep -E "Error|assert|Traceback|raise " "$WORK/adapter.out" | tail -8
  fi
  [ -n "${PIP:-}" ] && { echo "-- pip list (top) --"; "$PIP" list 2>/dev/null | head -15; }
  return 0
}

echo "== stranger sim: clone -> $WORK"
rm -rf "$WORK"
git clone -q "$SRC" "$WORK"; check "fresh clone" $?
cd "$WORK" || exit 1

"$PYBIN" -m venv .venv; check "venv (python >=3.12)" $?
PIP=".venv/bin/pip"; PY=".venv/bin/python"

"$PIP" install -q pytest >/dev/null 2>&1; check "install: pytest (PyPI)" $?
if [ "${DIANA_CUDA:-0}" != "1" ]; then
  "$PIP" install -q torch --index-url https://download.pytorch.org/whl/cpu >/dev/null 2>&1
  check "install: torch (CPU index)" $?
fi
"$PIP" install -q -e . >/dev/null 2>&1; check "install: pip install -e . (numpy/xlstm/pyro-ppl)" $?

PYOUT="$WORK/pytest.out"   # self-contained: never write outside the clone
"$PY" -m pytest tests/ -q > "$PYOUT" 2>&1
check "suite: pytest exits clean" $?
grep -qE '[0-9]+ passed' "$PYOUT" && ! grep -q ' failed' "$PYOUT"
check "suite: all passed, no failures" $?

# 180s: CI free runners are 2-core; torch+pyro cold boot can exceed 60s there
# (prime suspect for the three undiagnosable red runs of 12-31).
echo "Estimate pi by simulation" | timeout 180 "$PY" diana_cli.py >/dev/null 2>&1
check "CLI: one-shot boots and answers" $?

"$PY" - <<'EOF' > "$WORK/adapter.out" 2>&1
import os
import sys
sys.path.insert(0, 'foxcore/adapters')
sys.path.insert(0, 'cognitive_architecture')
sys.path.insert(0, 'reasoning_engine/hypergraph')
from diana_adapter import DianaAdapter
from orchestrator import CognitiveOrchestrator
orch = CognitiveOrchestrator()
a = DianaAdapter(orch)
assert len(a.allowed_actions) > 0, "manifest did not load"
assert '/home/lee' not in a.manifest_path, "sanctuary dev-tree path leaked"
assert a.manifest_path.startswith(os.path.abspath('.')), "manifest not repo-relative"
EOF
check "adapter: boots usable from in-repo manifest" $?

mkdir -p "$WORK/smoke"
DIANA_LEDGER_WRITER=/nonexistent/writer.py "$PY" - <<EOF >/dev/null 2>&1
import sys, os
sys.path.insert(0, 'memory')
import ledger_commits as lc
h = lc.append_commit({'content': 'smoke'}, ledger_path='$WORK/smoke/ledger.jsonl')
assert len(h) == 64 and lc.STANDALONE_MODE, "standalone ledger path failed"
EOF
check "ledger: standalone fallback commit (no family writer)" $?

echo "== summary: $pass passed, $fail failed"
autopsy
[ "$fail" -eq 0 ]
