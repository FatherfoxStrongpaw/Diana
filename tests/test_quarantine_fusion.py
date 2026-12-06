"""TDD for Task 2.2: fusion commit path honors quarantine-not-destroy.

Contract:
- judgment certainty < 0.5 (under-decided) → quarantined, NOT committed to
  the canonical memory store
- certainty >= 0.5 → committed as before (no behavior change for decided
  fusions)
- the quarantine entry carries full provenance (pair, verdict, certainty,
  tension, judge source)
"""
import json
import sys
from pathlib import Path
from unittest import mock

SCRIPTS = "/home/lee/.hermes-playground/scripts"
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
SRC = "/home/lee/.hermes-playground/projects/diana_v3_src"
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import diana_fusion  # noqa: E402


class FakeOrchestrator:
    """Records store_state calls without touching a real store."""
    calls = []

    class FakeIntegration:
        @staticmethod
        def store_state(**kwargs):
            FakeOrchestrator.calls.append(kwargs)
            return "state_test_fake"

    def __init__(self, *a, **k):
        self.integration = FakeOrchestrator.FakeIntegration


def _patch_orchestrator(monkeypatch):
    FakeOrchestrator.calls = []
    import cognitive_architecture.orchestrator as orch_mod
    monkeypatch.setattr(orch_mod, "CognitiveOrchestrator", FakeOrchestrator)


def test_underdecided_fusion_quarantined_not_committed(tmp_path, monkeypatch):
    _patch_orchestrator(monkeypatch)
    sidecar = tmp_path / "quarantine.jsonl"
    judgment = {"verdict": "tension", "certainty": 0.31, "tension": 0.42,
                "source": "fuzzy"}
    key, err = diana_fusion.commit_fusion((10, 20), judgment, fused=None,
                                          checkpoint_dir=str(tmp_path / "ckpt"),
                                          quarantine_path=str(sidecar))
    assert key is None
    assert err and err.startswith("quarantined:")
    assert FakeOrchestrator.calls == []          # nothing committed
    entry = json.loads(sidecar.read_text().strip().split("\n")[0])
    assert entry["provenance"]["pair"] == [10, 20]
    assert entry["provenance"]["certainty"] == 0.31
    assert entry["provenance"]["verdict"] == "tension"
    assert entry["reason"].startswith("under-decided fusion")


def test_decided_fusion_still_committed(tmp_path, monkeypatch):
    _patch_orchestrator(monkeypatch)
    sidecar = tmp_path / "quarantine.jsonl"
    judgment = {"verdict": "contradiction", "certainty": 0.88, "tension": 0.81,
                "source": "fuzzy"}
    key, err = diana_fusion.commit_fusion((30, 40), judgment, fused=None,
                                          checkpoint_dir=str(tmp_path / "ckpt"),
                                          quarantine_path=str(sidecar))
    assert key == "state_test_fake" and err is None
    assert len(FakeOrchestrator.calls) == 1      # committed as before
    assert not sidecar.exists()                  # nothing quarantined
