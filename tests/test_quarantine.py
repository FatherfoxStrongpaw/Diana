"""TDD for Task 2.1: quarantine-not-destroy sidecar (Vixen doctrine).

Contract:
- QuarantineStore.quarantine(state, reason, provenance) appends one JSON line
  to the sidecar file with provenance intact
- quarantine() NEVER mutates the source store it was given
- list_entries() reads the file back verbatim
- file is created lazily (no quarantine -> no file)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory.quarantine import QuarantineStore  # noqa: E402


def test_quarantine_appends_provenance(tmp_path):
    sidecar = tmp_path / "quarantine.jsonl"
    store = QuarantineStore(path=sidecar)
    state = {"state_id": "state_9999", "embedding": [0.1, 0.2], "answer": "A"}
    ok = store.quarantine(state, reason="near-tie 0.03",
                          provenance={"pair": "9999+8888", "confidence": 0.43})
    assert ok is True
    lines = sidecar.read_text().strip().split("\n")
    assert len(lines) == 1
    import json
    entry = json.loads(lines[0])
    assert entry["state"] == state
    assert entry["reason"] == "near-tie 0.03"
    assert entry["provenance"]["pair"] == "9999+8888"
    assert "quarantined_at" in entry


def test_quarantine_does_not_mutate_source_store(tmp_path):
    sidecar = tmp_path / "quarantine.jsonl"
    store = QuarantineStore(path=sidecar)
    source = {"states": [{"state_id": "state_1"}]}
    snapshot = json_snapshot(source)
    store.quarantine(source["states"][0], reason="test", provenance={})
    assert json_snapshot(source) == snapshot  # source untouched


def test_list_entries_roundtrip(tmp_path):
    sidecar = tmp_path / "quarantine.jsonl"
    store = QuarantineStore(path=sidecar)
    store.quarantine({"state_id": "s1"}, reason="r1", provenance={"a": 1})
    store.quarantine({"state_id": "s2"}, reason="r2", provenance={"b": 2})
    entries = store.list_entries()
    assert len(entries) == 2
    assert entries[0]["state"]["state_id"] == "s1"
    assert entries[1]["provenance"]["b"] == 2


def test_no_file_until_first_quarantine(tmp_path):
    sidecar = tmp_path / "quarantine.jsonl"
    store = QuarantineStore(path=sidecar)
    assert not sidecar.exists()
    assert store.list_entries() == []
    store.quarantine({"state_id": "s"}, reason="r", provenance={})
    assert sidecar.exists()


def json_snapshot(obj):
    import json
    return json.dumps(obj, sort_keys=True)
