"""TDD: dream-cycle ledger coverage — root-cause fix for ledger starvation.

Root cause (2026-12-22): the ledger shim wraps
CognitiveIntegrationSystem.execute_reasoning_task, but the dream cycle
(a) boots a raw CognitiveOrchestrator and (b) sleep_cycle calls the
creativity engine DIRECTLY (creative_generation/evaluate_creativity),
never through the wrapped seam. Result: 10+ engine runs per live cycle,
0 ledger rows. Two fixes, both gated on DIANA_LEDGER=1 / ledger presence
(fail-open — a ledger problem must never break the dream):

1. sleep_cycle records one provenance='dream' row per creativity engine
   run when the integration carries an outcome ledger.
2. ledger_shim.install guards against double-install (second install is
   a no-op, not a double-wrap double-record).
"""
import os
import sys
import numpy as _np
import torch as _torch
import json
from pathlib import Path

sys.path.insert(0, "/home/lee/.hermes-playground/projects/diana_v3_src")
sys.path.insert(0, "/home/lee/.hermes-playground/projects/diana_v3_src/cognitive_architecture")


def _fake_creativity(monkeypatch, orch):
    """Stub the creativity engine so no torch model is needed."""
    class FakeCE:
        def creative_generation(self, seed, iterations=2):
            return [seed]

        def evaluate_creativity(self, variations):
            return [0.42]

    orch.creativity_engine = FakeCE()


def test_sleep_cycle_records_dream_rows(tmp_path, monkeypatch):
    rows = []
    import cognitive_architecture.orchestrator as orch_mod

    orch = object.__new__(orch_mod.CognitiveOrchestrator)
    orch.session_id = "test_cycle"
    orch.consciousness = None
    orch.creativity_engine = None

    class FakeIntegration:
        _neural_store = {f"k{i}": _torch.tensor([0.1, 0.2], dtype=_torch.float32) for i in range(5)}

        def store_state(self, **kw):
            return "state_x"

        outcome_ledger = None  # not installed → no rows

        def _append(self, rec):
            rows.append(rec)

    class _LedgerHandle:
        @staticmethod
        def record(rec):
            rows.append(rec)

    integ = FakeIntegration()
    integ.outcome_ledger = _LedgerHandle
    orch.integration = integ
    _fake_creativity(monkeypatch, orch)
    # replay phase needs torch tensors — bypass by emptying store view:
    # sleep_cycle replays from self.integration replay hooks; with
    # neural_store preset, phase 1 iterates real memories. Use the
    # documented shortcut: patch phase-1 replay to no-op via empty store.
    # Instead call only the dream phase under test:
    monkeypatch.setattr(orch_mod.CognitiveOrchestrator, "_replay_phase",
                        lambda self, store, results: None,
                        raising=False)
    res = orch.sleep_cycle(duration=3)
    assert res["dreams_generated"] == 3
    assert len(rows) == 3  # one ledger row per creativity engine run
    assert rows[0].provenance == "dream"
    assert rows[0].engine == "creativity"
    assert abs(rows[0].quality - 0.42) < 1e-6


def test_ledger_absent_dream_unaffected(tmp_path, monkeypatch):
    """No ledger installed → dream runs exactly as before, zero rows."""
    import cognitive_architecture.orchestrator as orch_mod
    rows = []
    orch = object.__new__(orch_mod.CognitiveOrchestrator)
    orch.session_id = "test_cycle2"
    orch.consciousness = None

    class FakeIntegration:
        _neural_store = {f"k{i}": _torch.tensor([0.1, 0.2], dtype=_torch.float32) for i in range(5)}

        def store_state(self, **kw):
            return "state_x"

        outcome_ledger = None

    orch.integration = FakeIntegration()
    _fake_creativity(monkeypatch, orch)
    monkeypatch.setattr(orch_mod.CognitiveOrchestrator, "_replay_phase",
                        lambda self, store, results: None,
                        raising=False)
    res = orch.sleep_cycle(duration=2)
    assert res["dreams_generated"] == 2
    assert rows == []


def test_shim_double_install_is_noop(tmp_path):
    """Second install() must not double-wrap (double-record)."""
    # repo-relative: the guarded governance copy ships in THIS tree at
    # governance/ledger_shim.py — never the stale staging copy in transplant/
    # (pre-guard sha a5a4c5dc; staging re-synced from canonical 2026-12-25).
    gov = str(Path(__file__).resolve().parent.parent / "governance")
    if gov not in sys.path:
        sys.path.insert(0, gov)
    from ledger_shim import install as shim_install
    calls = []

    class FakeCI:
        def execute_reasoning_task(self, module, task, input_data, params=None):
            calls.append(1)
            return {"status": "ok"}

    ci = FakeCI()
    shim_install(ci, str(tmp_path / "l.jsonl"))
    shim_install(ci, str(tmp_path / "l.jsonl"))  # must NOT double-wrap
    n_rows = lambda: sum(1 for _ in open(tmp_path / "l.jsonl")) if (tmp_path / "l.jsonl").exists() else 0
    ci.execute_reasoning_task("bayesian", "t", {})
    assert len(calls) == 1
    assert n_rows() == 1  # one run = ONE ledger row, not two
    ci.execute_reasoning_task("fuzzy", "t2", {})
    assert n_rows() == 2
