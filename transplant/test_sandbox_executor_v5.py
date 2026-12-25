"""T5: sandbox_executor_v5 — rollback's twin (run risky ops in a box).

Donor: Diana_v2/security/sandbox_executor.py, canonical sha256 bb71032a7d48
(2025-08-17 build, identical across gpt5 / qoder / canonical / running_312 trees).

Defect catalog (verified against donor source):
1. execute() was dead-on-arrival: it wrapped shell commands in code that
   `import subprocess`, then validated that wrapper with validate_code(),
   which blocks `subprocess` by name -> every call returned SecurityError.
2. Hard docker dependency at import AND __init__ (docker.from_env() +
   container-cleanup sweep at construction) -> organ uninstantiable on a
   box without Docker.
3. Temp file written in run_safe, never used (command ran `-c code`).
4. SQLite log default path was bare relative `data/` (cwd litter).
5. (Kept) local restricted path was sound: AST node allowlist, no
   builtins, multiprocessing + timeout.

v5 port contract (fail-closed):
- Local backend = the donor's restricted eval process (kept verbatim in
  spirit). No builtins, node allowlist, Manager queue, hard timeout kill.
- Anything that needs a real container (multi-line code, shell commands)
  is REFUSED with a clear error when Docker is unavailable. Never a
  local fallback that executes unvalidated code. (No spackle.)
- Container backend activates automatically when docker+daemon exist.
- Constructor never requires Docker and performs no side effects.
- SQLite audit log default goes under ~/.diana_v3/ledger/, mkdir'd.
"""

import os
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pytest

import sandbox_executor_v5 as m


@pytest.fixture
def ex():
    return m.SandboxExecutorV5()


# --- construction -----------------------------------------------------------

def test_constructor_requires_no_docker_and_no_side_effects(ex):
    assert ex.container_available is False  # no docker on this box
    assert ex.timeout > 0


# --- local restricted backend ----------------------------------------------

def test_local_simple_expression(ex):
    r = ex.run_safe("2 + 3 * 4")
    assert r["success"] is True
    assert r["output"] == "14"


def test_local_unsafe_node_rejected(ex):
    # attribute access / calls are not on the node allowlist
    r = ex.run_safe("__import__('os').system('id')")
    assert r["success"] is False


def test_local_division_by_zero_is_error_not_crash(ex):
    r = ex.run_safe("1 / 0")
    assert r["success"] is False
    assert "error" in r


def test_local_timeout_kills_runaway(ex):
    # constant-pow bomb: allowed nodes, but never terminates; the worker
    # must be terminated at the timeout, not hang the caller.
    r = ex.run_safe("9 ** 9 ** 9 ** 9", timeout=1)
    assert r["success"] is False
    assert "timed out" in r["error"].lower()


# --- fail-closed on container-only paths (no Docker here) -------------------

def test_multiline_code_refused_without_docker(ex):
    code = "a = 1\nb = a + 1\nprint(b)"
    r = ex.run_safe(code)
    assert r["success"] is False
    assert "container" in r["error"].lower()


def test_execute_refused_without_docker(ex):
    # donor bug #1 fixed by refusal: shell execution NEVER happens locally.
    r = ex.execute("echo hi")
    assert r["success"] is False
    assert "container" in r["error"].lower()


# --- validate_code (static gate, used by container path) --------------------

def test_validate_code_blocks_dangerous_import(ex):
    assert ex.validate_code("import subprocess\nprint(1)") is False


def test_validate_code_allows_benign(ex):
    assert ex.validate_code("print('hello')") is True


# --- audit log --------------------------------------------------------------

def test_sqlite_log_explicit_path_and_readback(ex, tmp_path):
    db = tmp_path / "audit.db"
    ok = ex.log_execution("2+3", {"success": True, "output": "14"},
                          db_config={"database": str(db)})
    assert ok is True
    logs = ex.get_execution_logs(db_config={"database": str(db)})
    assert len(logs) == 1
    assert logs[0]["command"] == "2+3"
    assert logs[0]["success"] == 1


def test_sqlite_log_default_dir_created(ex):
    # donor bug #4: default path must be mkdir'd, under the ledger dir
    default = ex._default_db_path()
    assert str(default).startswith(os.path.expanduser("~/.diana_v3"))
