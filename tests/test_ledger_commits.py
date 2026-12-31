"""TDD for Task 3.1: ledger-backed memory commits.

Contract:
- Every fusion commit and every quarantine writes ONE hash-chained record
  to the Diana memory ledger (default ~/.diana_v3/memory_ledger.jsonl,
  overridable via DIANA_LEDGER_PATH — conftest isolates it in tests).
- Hashing is NOT duplicated: the shim imports rec_hash() from the existing
  fail-closed identity ledger writer at
  ~/.hermes-playground/identity/ledger_write.py.
- Fail closed: append refuses (raises LedgerChainError) if the existing
  chain does not verify; a corrupt or tampered line blocks further writes.
- Chain-walk over the last N entries validates (seq continuity, prev_hash
  links, rec_hash recomputation).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory.ledger_commits import (  # noqa: E402
    LedgerChainError,
    append_commit,
    verify_chain,
)

# diana_fusion lives outside this repo today (fusion CLI layer; depends on
# private tree organs). Env-overridable; honest skip on stranger boxes.
import pytest  # noqa: E402
FUSION_DIR = os.environ.get("DIANA_FUSION_PATH", "/home/lee/.hermes-playground/scripts")
if FUSION_DIR and os.path.isdir(FUSION_DIR) and FUSION_DIR not in sys.path:
    sys.path.insert(0, FUSION_DIR)
try:
    import diana_fusion  # noqa: E402
except ImportError:
    pytest.skip("diana_fusion not available (optional/private module; set DIANA_FUSION_PATH)", allow_module_level=True)
from memory.quarantine import QuarantineStore  # noqa: E402


def _read(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def test_hashing_is_imported_not_duplicated():
    """The shim must use the identity writer's rec_hash, not its own."""
    import memory.ledger_commits as lc
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "identity_ledger_write", "/home/lee/.hermes-playground/identity/ledger_write.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sample = {"type": "memory-commit", "seq": 1, "prev_hash": "0" * 64,
              "date": "2026-11-28", "kind": "probe"}
    assert lc._rec_hash(sample) == mod.rec_hash(sample)


def test_append_chains_two_records(tmp_path):
    ledger = tmp_path / "memory_ledger.jsonl"
    h1 = append_commit({"type": "memory-commit", "kind": "test_a",
                        "payload": {"x": 1}}, ledger_path=str(ledger))
    h2 = append_commit({"type": "memory-commit", "kind": "test_b",
                        "payload": {"x": 2}}, ledger_path=str(ledger))
    assert h1 != h2
    recs = _read(ledger)
    assert len(recs) == 2
    assert recs[0]["seq"] == 1 and recs[1]["seq"] == 2
    assert recs[0]["prev_hash"] == "0" * 64
    assert recs[1]["prev_hash"] == h1
    assert verify_chain(recs) is True


def test_chain_walk_last_5(tmp_path):
    ledger = tmp_path / "memory_ledger.jsonl"
    hashes = [append_commit({"type": "memory-commit", "kind": "walk",
                             "n": i}, ledger_path=str(ledger))
              for i in range(5)]
    recs = _read(ledger)
    assert verify_chain(recs) is True
    assert [r["hash"] for r in recs] == hashes


def test_fail_closed_on_corrupt_chain(tmp_path):
    ledger = tmp_path / "memory_ledger.jsonl"
    append_commit({"type": "memory-commit", "kind": "ok"}, ledger_path=str(ledger))
    # tamper with the stored hash
    lines = ledger.read_text().splitlines()
    bad = json.loads(lines[0])
    bad["hash"] = "f" * 64
    lines[0] = json.dumps(bad)
    ledger.write_text("\n".join(lines) + "\n")
    try:
        append_commit({"type": "memory-commit", "kind": "after_corruption"},
                      ledger_path=str(ledger))
        raise AssertionError("append must fail closed on a broken chain")
    except LedgerChainError:
        pass
    # nothing appended after the refusal
    assert len(_read(ledger)) == 1


def test_fusion_commit_writes_ledger_entry(tmp_path, monkeypatch):
    class FakeOrch:
        calls = []

        class FakeIntegration:
            @staticmethod
            def store_state(**kw):
                FakeOrch.calls.append(kw)
                return "state_ledger_test"

        def __init__(self, *a, **k):
            self.integration = FakeOrch.FakeIntegration

    import cognitive_architecture.orchestrator as orch_mod
    monkeypatch.setattr(orch_mod, "CognitiveOrchestrator", FakeOrch)
    ledger = tmp_path / "memory_ledger.jsonl"
    judgment = {"verdict": "contradiction", "certainty": 0.9,
                "tension": 0.7, "source": "fuzzy"}
    key, err = diana_fusion.commit_fusion((1, 2), judgment, fused=None,
                                          checkpoint_dir=str(tmp_path / "ck"),
                                          quarantine_path=str(tmp_path / "q.jsonl"),
                                          ledger_path=str(ledger))
    assert key == "state_ledger_test" and err is None
    recs = _read(ledger)
    assert len(recs) == 1
    r = recs[0]
    assert r["kind"] == "fusion_commit"
    assert r["state_key"] == "state_ledger_test"
    assert r["provenance"]["pair"] == [1, 2]
    assert r["provenance"]["certainty"] == 0.9
    assert verify_chain(recs) is True


def test_quarantine_writes_ledger_entry(tmp_path):
    ledger = tmp_path / "memory_ledger.jsonl"
    store = QuarantineStore(path=tmp_path / "q.jsonl", ledger_path=str(ledger))
    store.quarantine({"state_id": "s1"}, reason="near-tie",
                     provenance={"pair": "1+2"})
    recs = _read(ledger)
    assert len(recs) == 1
    r = recs[0]
    assert r["kind"] == "quarantine"
    assert r["provenance"]["reason"] == "near-tie"
    assert r["provenance"]["module"] == "fusion_quarantine"
    assert verify_chain(recs) is True


def test_quarantine_ledger_failure_does_not_lose_sidecar_entry(tmp_path, monkeypatch):
    """Fail-closed on the ledger, but the quarantine sidecar line is the
    safety artifact: it must still be written, and the failure surfaced."""
    store = QuarantineStore(path=tmp_path / "q.jsonl",
                            ledger_path=str(tmp_path / "led.jsonl"))
    monkeypatch.setattr("memory.ledger_commits.append_commit",
                        lambda *a, **k: (_ for _ in ()).throw(LedgerChainError("broken")))
    ok = store.quarantine({"state_id": "s"}, reason="r", provenance={})
    assert ok is True
    entries = store.list_entries()
    assert len(entries) == 1 and entries[0]["ledger_error"].startswith("LedgerChainError")
