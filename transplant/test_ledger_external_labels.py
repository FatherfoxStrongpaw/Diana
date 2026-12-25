"""TDD: OutcomeLedger external-label upgrade (Jev capture side).

The decision head refuses heuristic-graded rows. This closes the loop:
when external verification arrives (family verdict, bus-confirmed task
result), the row's label source upgrades in place WITHOUT rewriting
history — the hash chain stays append-only, the upgrade is itself a
chained row referencing the original.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pytest

from outcome_ledger import OutcomeLedger


def _ledger(tmp_path):
    return OutcomeLedger(path=str(tmp_path / "outcomes.jsonl"))


def _record(led, task_id="t1", quality=0.9):
    from outcome_ledger import OutcomeRecord
    import time as _t
    return led.record(OutcomeRecord(
        task_id=task_id, engine="fuzzy", task_type="estimate",
        operation="evaluate", timestamp=_t.time(),
        success=True, quality=quality, params={},
        provenance="engine-run"))


def test_rows_carry_label_source(tmp_path):
    led = _ledger(tmp_path)
    _record(led)
    row = json.loads((tmp_path / "outcomes.jsonl").read_text().strip())
    assert row["label_source"] == "heuristic"


def test_mark_external_appends_chained_upgrade(tmp_path):
    led = _ledger(tmp_path)
    _record(led, "t1")
    ok = led.mark_external("t1", verifier="family", verdict="confirmed")
    assert ok is True
    rows = [json.loads(l) for l in
            (tmp_path / "outcomes.jsonl").read_text().strip().splitlines()]
    assert rows[0]["label_source"] == "heuristic"   # history NOT rewritten
    up = rows[1]
    assert up["operation"] == "label_upgrade"
    assert up["upgrades_task"] == "t1"
    assert up["label_source"] == "external"
    assert up["verifier"] == "family"
    # chain continuity preserved
    assert up["_prev_sha"] == rows[0]["_sha"]


def test_mark_external_unknown_task_fails_closed(tmp_path):
    led = _ledger(tmp_path)
    assert led.mark_external("nope", verifier="family") is False


def test_head_sees_upgraded_rows_as_external(tmp_path):
    led = _ledger(tmp_path)
    for i in range(25):
        _record(led, f"t{i}")
    for i in range(25):
        led.mark_external(f"t{i}", verifier="family")
    import jev_decision_head_v5 as m
    rows = m.load_ledger(str(tmp_path / "outcomes.jsonl"))
    report = m.JevDecisionHead.instrument(rows)
    # instrument counts base rows by their CURRENT label: heuristic base
    # rows with an external upgrade are externally-verified
    assert report["trainable_now"] is True
    head = m.JevDecisionHead.train(rows)
    assert head is not None
