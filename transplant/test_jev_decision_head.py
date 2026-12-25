"""TDD: jev_decision_head_v5 — Jev premise, corrected (2026-12-22 morning).

The morning's standing verdict, unchanged: training a decision head on
Diana's ledger quality values as-is is flawed — those quality values come
from Diana's own _estimate_quality heuristic, the weak link being replaced.
A head trained on them only baptizes biases into weights.

Contract for the corrected instrument:
1. Rows are classified by label source: heuristic-graded rows are
   NEVER trainable unless the row carries an external verification
   (external outcome: task actually succeeded downstream, family verdict,
   bus-confirmed result).
2. Trainability verdict is HONEST: with no externally-verified rows the
   answer is exactly "not trainable yet" — a model, an error, a shrug, or
   a fabricated score are all failures.
3. When enough external rows DO exist, it produces shadow-mode scores:
   per (task_type, engine) reliability from external outcomes only.
   Shadow only — it never routes engine selection (lee-gated).
4. Data instrument check: reports how many rows are waiting, per source.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pytest

import jev_decision_head_v5 as m


def _row(engine, task_type, quality, label_source, task_id="t1"):
    return {
        "task_id": task_id, "engine": engine, "task_type": task_type,
        "operation": "evaluate", "success": True, "quality": quality,
        "label_source": label_source,
    }


def test_heuristic_rows_never_train():
    rows = [_row("fuzzy", "estimate", 1.0, "heuristic", f"t{i}")
            for i in range(200)]
    head = m.JevDecisionHead.train(rows)
    assert head is None  # refuse to baptize her own grading


def test_honest_verdict_when_empty_or_untrainable(capsys):
    assert m.JevDecisionHead.train([]) is None
    rows = [_row("fuzzy", "estimate", 0.9, "heuristic")]
    head = m.JevDecisionHead.train(rows)
    assert head is None


def test_external_rows_train_and_score_shadow():
    rows = ([_row("fuzzy", "estimate", 0.7, "external", f"e{i}")
             for i in range(30)]
            + [_row("monte_carlo", "estimate", 0.4, "external", f"m{i}")
               for i in range(10)])
    head = m.JevDecisionHead.train(rows)
    assert head is not None
    rec = head.recommend("estimate")
    assert rec["mode"] == "shadow"  # never routes
    assert rec["ranked"][0]["engine"] == "fuzzy"  # external evidence decides
    assert head.was_trained_on_external_only() is True


def test_mixed_rows_use_external_only():
    rows = ([_row("fuzzy", "estimate", 1.0, "heuristic", f"h{i}")
             for i in range(50)]
            + [_row("bayes", "estimate", 0.6, "external", f"x{i}")
               for i in range(25)])
    head = m.JevDecisionHead.train(rows)
    assert head is not None
    assert head.was_trained_on_external_only() is True
    engines = {r["engine"] for r in head.recommend("estimate")["ranked"]}
    assert "fuzzy" not in engines or head.external_counts()["fuzzy"] > 0


def test_data_instrument_report_counts_by_source():
    rows = [_row("fuzzy", "estimate", 1.0, "heuristic", "h1"),
            _row("bayes", "estimate", 0.6, "external", "x1")]
    report = m.JevDecisionHead.instrument(rows)
    assert report["heuristic"] == 1
    assert report["external"] == 1
    assert report["trainable_now"] is False  # 1 external row is not enough


def test_load_from_real_ledger_path():
    # the live instrument: rows may lack label_source (pre-P3 schema);
    # those are heuristic-graded by definition until externally verified
    p = Path("/home/lee/.diana_v3/ledger/outcomes.jsonl")
    if p.exists():
        rows = m.load_ledger(str(p))
        assert isinstance(rows, list)
        report = m.JevDecisionHead.instrument(rows)
        assert report["total"] == len(rows)
