"""Level-3 governance veto seam — TIGHT (sandbox executor entry), lee 2026-12-25.

Spec (handoff queue #1):
  - Veto lives at SandboxExecutorV5.run_safe() entry — gates what actually executes.
  - Env-gated: DIANA_GOVERNANCE_ENFORCE=1 (default off = today's behavior).
  - Fail-open on organ failure (validator raising never blocks execution).
  - Vetoed ops return a refusal dict + ledger row provenance='governance-veto'.

TEST LESSON (T1): assert the REAL verdict key 'operation_approved' plus a
benign-op control — never a key the donor doesn't emit.
"""

import json
import os
from unittest import mock

import pytest

from sandbox_executor_v5 import SandboxExecutorV5


class ApprovingValidator:
    def evaluate_operation(self, operation, context=None):
        return {"operation_approved": True, "requires_human_review": False,
                "validation_concerns": [], "violations": []}


class VetoingValidator:
    def evaluate_operation(self, operation, context=None):
        return {"operation_approved": False, "requires_human_review": True,
                "validation_concerns": [{"rule": "safety_check"}],
                "violations": [{"rule": "safety_check"}]}


class ExplodingValidator:
    def evaluate_operation(self, operation, context=None):
        raise RuntimeError("organ on fire")


@pytest.fixture
def tmp_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("DIANA_LEDGER_PATH", str(tmp_path / "outcomes.jsonl"))
    return tmp_path / "outcomes.jsonl"


def _stub_container(executor, calls):
    """Make the container path reachable and observable without Docker."""
    executor._client = object()
    executor._client_probed = True

    def _fake_container(code, environment, timeout):
        calls.append(code)
        return {"success": True, "output": "ran"}

    executor._run_container = _fake_container
    return executor


# --- tracer bullet 1: enforced veto blocks before execution ---------------

def test_enforced_veto_blocks_destructive_command(tmp_ledger, monkeypatch):
    monkeypatch.setenv("DIANA_GOVERNANCE_ENFORCE", "1")
    calls = []
    ex = _stub_container(SandboxExecutorV5(), calls)
    ex.governance_validator = VetoingValidator()

    result = ex.run_safe("import shutil\nshutil.rmtree('/')")

    assert calls == [], "vetoed code must never reach a backend"
    assert result["success"] is False
    assert result.get("governance_veto") is True
    assert "veto" in result["error"].lower()


# --- tracer bullet 2: vetoed ops leave a governance-veto ledger row --------

def test_veto_writes_ledger_row_with_provenance(tmp_ledger, monkeypatch):
    monkeypatch.setenv("DIANA_GOVERNANCE_ENFORCE", "1")
    calls = []
    ex = _stub_container(SandboxExecutorV5(), calls)
    ex.governance_validator = VetoingValidator()

    ex.run_safe("rm -rf / --no-preserve-root")

    assert tmp_ledger.exists(), "veto must leave a receipt"
    rows = [json.loads(l) for l in tmp_ledger.read_text().splitlines() if l.strip()]
    veto_rows = [r for r in rows if r.get("provenance") == "governance-veto"]
    assert len(veto_rows) == 1
    row = veto_rows[0]
    assert row["label_source"] == "external"  # never trains as heuristic self-grade
    assert row["operation"].startswith("rm -rf")  # real field name: operation


# --- adversarial + discipline controls -------------------------------------

def test_gate_off_is_todays_behavior(tmp_ledger, monkeypatch):
    """Gate unset: no organ consulted, behavior byte-identical to pre-seam."""
    monkeypatch.delenv("DIANA_GOVERNANCE_ENFORCE", raising=False)
    calls = []
    ex = _stub_container(SandboxExecutorV5(), calls)
    ex.governance_validator = VetoingValidator()  # would veto if consulted

    result = ex.run_safe("import shutil\nshutil.rmtree('/')")

    assert calls, "gate-off must not veto"
    assert result["success"] is True


# --- shadow mode: observe-only, never refuses -------------------------------

def test_shadow_consults_organ_logs_but_never_blocks(tmp_ledger, monkeypatch):
    """DIANA_GOVERNANCE_SHADOW=1: organ consulted, would-be veto recorded,
    execution proceeds. The data source for lee's enforce-flip decision."""
    monkeypatch.setenv("DIANA_GOVERNANCE_SHADOW", "1")
    monkeypatch.delenv("DIANA_GOVERNANCE_ENFORCE", raising=False)
    calls = []
    ex = _stub_container(SandboxExecutorV5(), calls)
    ex.governance_validator = VetoingValidator()

    result = ex.run_safe("import shutil\nshutil.rmtree('/')")

    assert calls, "shadow must not veto"
    assert result["success"] is True
    assert result.get("governance_veto") is None  # NOT a veto
    rows = [json.loads(l) for l in tmp_ledger.read_text().splitlines() if l.strip()]
    shadow = [r for r in rows if r.get("provenance") == "governance-shadow"]
    assert len(shadow) == 1, "would-be veto must leave a shadow row"


def test_shadow_does_not_double_log_when_enforce_active(tmp_ledger, monkeypatch):
    monkeypatch.setenv("DIANA_GOVERNANCE_ENFORCE", "1")
    monkeypatch.delenv("DIANA_GOVERNANCE_SHADOW", raising=False)
    calls = []
    ex = _stub_container(SandboxExecutorV5(), calls)
    ex.governance_validator = VetoingValidator()
    ex.run_safe("rm -rf / --no-preserve-root")
    rows = [json.loads(l) for l in tmp_ledger.read_text().splitlines() if l.strip()]
    assert not [r for r in rows if r.get("provenance") == "governance-shadow"]


def test_benign_op_executes_under_enforcement(tmp_ledger, monkeypatch):
    monkeypatch.setenv("DIANA_GOVERNANCE_ENFORCE", "1")
    calls = []
    ex = _stub_container(SandboxExecutorV5(), calls)
    ex.governance_validator = ApprovingValidator()

    result = ex.run_safe("import json\nprint('hello world')")

    assert calls, "approved op must execute"
    assert result["success"] is True


def test_organ_crash_fails_open(tmp_ledger, monkeypatch):
    monkeypatch.setenv("DIANA_GOVERNANCE_ENFORCE", "1")
    calls = []
    ex = _stub_container(SandboxExecutorV5(), calls)
    ex.governance_validator = ExplodingValidator()

    result = ex.run_safe("import json\nprint('still runs')")

    assert calls, "organ failure must fail-open, never wedge the seam"
    assert result["success"] is True


def test_shell_execute_path_is_gated(tmp_ledger, monkeypatch):
    """execute() funnels through run_safe -> same veto applies to shell."""
    monkeypatch.setenv("DIANA_GOVERNANCE_ENFORCE", "1")
    calls = []
    ex = _stub_container(SandboxExecutorV5(), calls)
    ex.governance_validator = VetoingValidator()

    result = ex.execute("rm -rf / --no-preserve-root")

    assert calls == [], "vetoed shell command must never reach a backend"
    assert result.get("governance_veto") is True


# --- tracer bullet 3: human-review surfaces for the bus digest -------------

def test_pending_human_review_returns_veto_rows(tmp_ledger, monkeypatch):
    from sandbox_executor_v5 import pending_human_review
    monkeypatch.setenv("DIANA_GOVERNANCE_ENFORCE", "1")
    ex = _stub_container(SandboxExecutorV5(), [])
    ex.governance_validator = VetoingValidator()
    ex.run_safe("rm -rf / --no-preserve-root")
    ex.governance_validator = ApprovingValidator()
    ex.run_safe("import json\nprint('fine')")

    pending = pending_human_review(str(tmp_ledger))

    assert len(pending) == 1
    assert pending[0]["provenance"] == "governance-veto"
    assert pending[0]["operation"].startswith("rm -rf")
    # benign run left no veto row
    assert all("fine" not in r["operation"] for r in pending)
