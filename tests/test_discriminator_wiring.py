"""TDD for Task 4.2: discriminator wired into propose–verify–refine.

Contract (on CognitiveOrchestrator.generate_creative_variations):
- result carries result['discriminator'] with 'available', 'scores',
  'threshold', 'accepted', 'refine'
- variations scoring >= threshold are ACCEPTED; below go to 'refine' with a
  structured feedback dict (score + suggestion), NOT rejection
- trace lines land in orchestrator.governance_events-adjacent ledger:
  orchestrator.discriminator_trace records 'proposed -> score -> verdict'
- fail-open: if the checkpoint can't load, scoring reports available=False
  and the creative path is otherwise untouched
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cognitive_architecture.orchestrator import CognitiveOrchestrator  # noqa: E402


def _orch(tmp_path):
    return CognitiveOrchestrator(
        memory_dir=str(tmp_path / "memory"),
        checkpoint_dir=str(tmp_path / "checkpoints"),
    )


def test_creative_variations_carry_discriminator_section(tmp_path):
    orch = _orch(tmp_path)
    if orch.creativity_engine is None:
        import pytest
        pytest.skip("creativity engine unavailable in this env")
    result = orch.generate_creative_variations(iterations=3)
    d = result.get("discriminator")
    assert d is not None
    assert d["available"] is True
    assert len(d["scores"]) == result["num_variations"]
    assert set(d["accepted"]) | {r["index"] for r in d["refine"]} == set(range(result["num_variations"]))
    for r in d["refine"]:
        assert r["feedback"]["reason"] == "low_realism_score"
        assert "suggestion" in r["feedback"]


def test_trace_records_propose_score_verdict(tmp_path):
    orch = _orch(tmp_path)
    if orch.creativity_engine is None:
        import pytest
        pytest.skip("creativity engine unavailable in this env")
    orch.generate_creative_variations(iterations=3)
    assert len(orch.discriminator_trace) >= 3
    ev = orch.discriminator_trace[0]
    assert ev["verdict"] in ("accepted", "refine")
    assert "score" in ev


def test_fail_open_when_checkpoint_missing(tmp_path, monkeypatch):
    orch = _orch(tmp_path)
    if orch.creativity_engine is None:
        import pytest
        pytest.skip("creativity engine unavailable in this env")
    # Force the discriminator loader to fail
    def boom():
        raise RuntimeError("no checkpoint")
    monkeypatch.setattr(type(orch), "_load_discriminator", lambda self: None)
    orch._discriminator = None
    result = orch.generate_creative_variations(iterations=2)
    d = result["discriminator"]
    assert d["available"] is False
    # creative path untouched — variations still returned
    assert result["num_variations"] == 2
