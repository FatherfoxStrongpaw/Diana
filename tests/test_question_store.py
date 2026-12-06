"""Tests for memory/question_store.py — the ported self-initiated-question
discipline from the live bus layer. Each test maps to a real incident."""

import json
import os
import sys
import time
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory.question_store import (  # noqa: E402
    QuestionStore, contradiction_id, confidences_changed,
    age_out_outstanding, _store_lock, _load_store, _save_store,
    REOPEN_EPSILON,
)


def _store(tmp_path):
    return QuestionStore(str(tmp_path / "questions.json"))


def _ok_post(posts):
    return lambda body: (posts.append(body) or True)


# --------------------------------------------------------------- basics

def test_contradiction_id_order_independent():
    assert contradiction_id("a", "b") == contradiction_id("b", "a")
    assert contradiction_id("a", "b") != contradiction_id("a", "c")


def test_confidences_changed_rules():
    # unchanged -> False (the anti-reflood rule)
    assert confidences_changed([0.43, 0.45], [0.435, 0.452]) is False
    # materially moved -> True
    assert confidences_changed([0.43, 0.45], [0.60, 0.45]) is True
    # missing/degenerate -> True (never silently suppress)
    assert confidences_changed(None, [0.4, 0.5]) is True
    assert confidences_changed([0.4], [0.4, 0.5]) is True
    assert confidences_changed(["x", 0.5], [0.4, 0.5]) is True


# --------------------------------------------------------- ask discipline

def test_ask_once_no_reask_until_resolved(tmp_path):
    qs = _store(tmp_path)
    posts = []
    cid = contradiction_id("state_1", "state_2")
    r1 = qs.maybe_ask(cid, "which is right?", [0.43, 0.45],
                      _ok_post(posts), dream_key="state_9")
    assert r1["asked"] is True
    r2 = qs.maybe_ask(cid, "which is right?", [0.43, 0.45], _ok_post(posts))
    assert r2["asked"] is False
    assert "outstanding" in r2["reason"]
    assert len(posts) == 1  # the flood lesson: exactly one post


def test_resolved_stays_resolved_while_confidences_unchanged(tmp_path):
    qs = _store(tmp_path)
    posts = []
    cid = contradiction_id("a", "b")
    r = qs.maybe_ask(cid, "q", [0.43, 0.45], _ok_post(posts))
    assert r["asked"]
    qs.resolve(r["question_id"], "neither yet — need data")
    r2 = qs.maybe_ask(cid, "q", [0.43, 0.45], _ok_post(posts))
    assert r2["asked"] is False
    assert "already resolved" in r2["reason"]
    # but materially moved confidences legitimately reopen
    r3 = qs.maybe_ask(cid, "q", [0.62, 0.45], _ok_post(posts))
    assert r3["asked"] is True


def test_failed_post_is_not_recorded_outstanding(tmp_path):
    qs = _store(tmp_path)
    posts = []
    cid = contradiction_id("a", "b")
    r = qs.maybe_ask(cid, "q", [0.4, 0.5], lambda body: (posts.append(body) or False))
    assert r["asked"] is False and r["reason"] == "retry: post failed"
    snap = qs.snapshot()
    assert cid not in snap["outstanding"]
    # retry next cycle succeeds
    r2 = qs.maybe_ask(cid, "q", [0.4, 0.5], _ok_post(posts))
    assert r2["asked"] is True


# ------------------------------------------------------------- resolution

def test_direct_resolver_reply_with_marker_resolves(tmp_path):
    qs = _store(tmp_path)
    cid = contradiction_id("a", "b")
    r = qs.maybe_ask(cid, "q", [0.4, 0.5], _ok_post([]))
    qid = r["question_id"]
    # broadcast / wrong sender never resolves
    bad = qs.check_for_resolution("someone_else", "diana", f"re {qid}: yes")
    assert bad["resolved"] is False
    # correct direct reply resolves
    good = qs.check_for_resolution("sanctuary", "diana", f"re {qid}: keep both")
    assert good["resolved"] is True
    snap = qs.snapshot()
    assert cid in snap["resolved"]
    assert snap["resolved"][cid]["answer"] == "keep both"


def test_reply_quoting_id_without_marker_does_not_resolve(tmp_path):
    """Verifier finding: a bare substring match could consume a reply that
    quotes the id while asking a real question."""
    qs = _store(tmp_path)
    r = qs.maybe_ask(contradiction_id("a", "b"), "q", [0.4, 0.5], _ok_post([]))
    evt = f"about {r['question_id']} — now a NEW question: what is pi?"
    res = qs.check_for_resolution("sanctuary", "diana", evt)
    assert res["resolved"] is False


def test_resolve_unknown_question_id(tmp_path):
    qs = _store(tmp_path)
    assert qs.resolve("q_nope", "x")["resolved"] is False


# --------------------------------------------------------------- age-out

def test_age_out_moves_old_outstanding_to_timed_out_bucket(tmp_path):
    qs = _store(tmp_path)
    path = qs.store_path
    # hand-plant an 11-day-old outstanding question
    old = (datetime.now() - timedelta(days=11)).strftime("%Y-%m-%dT%H:%M:%S")
    fresh = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%S")
    _save_store(path, {"outstanding": {
        "old_cid": {"question_id": "q_old", "asked_at": old},
        "new_cid": {"question_id": "q_new", "asked_at": fresh},
    }, "resolved": {}})
    with _store_lock(path):
        st = _load_store(path)
        moved = age_out_outstanding(st)
        _save_store(path, st)
    assert moved == 1
    snap = qs.snapshot()
    assert "old_cid" in snap["timed_out"]      # preserved, not deleted
    assert "old_cid" not in snap["outstanding"]
    assert "new_cid" in snap["outstanding"]    # still alive


def test_age_out_keeps_unparsable_dates(tmp_path):
    path = str(tmp_path / "questions.json")
    _save_store(path, {"outstanding": {
        "weird": {"question_id": "q", "asked_at": "not-a-date"}},
        "resolved": {}})
    with _store_lock(path):
        st = _load_store(path)
        assert age_out_outstanding(st) == 0
    assert "weird" in _load_store(path)["outstanding"]


# ------------------------------------------------- concurrency safety

def test_store_writes_are_atomic_and_lockable(tmp_path):
    """Two sequential lockers must not corrupt each other (the concurrent
    cycle/subscriber case at minimum must survive serialized access)."""
    path = str(tmp_path / "questions.json")
    for i in range(20):
        with _store_lock(path):
            st = _load_store(path)
            st.setdefault("outstanding", {})[f"c{i}"] = {"n": i}
            _save_store(path, st)
    st = _load_store(path)
    assert len(st["outstanding"]) == 20
    assert all(v["n"] == int(k[1:]) for k, v in st["outstanding"].items())


def test_reopen_epsilon_value():
    assert REOPEN_EPSILON == 0.01
