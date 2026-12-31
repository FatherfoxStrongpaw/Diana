"""Question store — the self-initiated-question discipline, ported from the
live bus layer (scripts/diana_questions.py, root-caused 2026-11-25..28).

The lessons this module carries (each paid for in real bus incidents):

- One outstanding question per contradiction. No re-ask until resolved —
  a question engine that fires every cycle is bus spam (the 416/4258-message
  templated flood).
- Atomic check-then-post: the outstanding check, the post, and the record
  all happen inside an exclusive file lock, so a concurrent cycle and a
  reply subscriber can never double-post or lose an update.
- A resolved contradiction STAYS resolved unless the underlying confidences
  actually moved (REOPEN_EPSILON) — resolved-only dedupe re-asked settled
  questions forever.
- Outstanding questions nobody answered age out into a preserved
  `timed_out` bucket (layer, never delete) so dead asks stop pinning pairs.
- A reply from the asked party resolves; the 're <qid>:' protocol marker
  must be IN the message content because the transport stores content only.

This module is transport-agnostic: the caller injects post_fn(body)->bool.
No bus, no subscriber imports — the orchestrator's sleep cycle or any host
wires it to whatever transport it has.
"""
import hashlib
import json
import os
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

# Windows portability (carl's stranger deep-dive, 2026-12-31): fcntl is
# POSIX-only; an unconditional import aborted pytest collection on Windows
# (whole suite dead on arrival). On Windows, msvcrt.locking provides the
# same exclusive lock. Neither available -> no-op lock with a warning:
# single-process use stays correct; concurrent writers must not rely on it.
import sys as _sys
if _sys.platform == "win32":
    import msvcrt as _msvcrt
    HAVE_FLOCK = True
else:
    try:
        import fcntl as _fcntl
        HAVE_FLOCK = True
    except ImportError:  # non-POSIX, non-Windows
        HAVE_FLOCK = False

REOPEN_EPSILON = 0.01        # confidences must move more than this to reopen
OUTSTANDING_MAX_AGE_DAYS = 10  # unanswered asks retire to timed_out
RESOLVE_MARKER = "re {qid}:"
# Portability (2026-12-15): the resolver is the family bus box by default.
# Standalone machines: set DIANA_RESOLVER, and/or pass a local post_fn —
# this store never dials the network itself; the caller injects transport.
DEFAULT_RESOLVER = os.environ.get("DIANA_RESOLVER", "sanctuary")


def contradiction_id(k1: str, k2: str) -> str:
    """Stable id for a contradiction pair, order-independent."""
    pair = "|".join(sorted([k1, k2]))
    return hashlib.sha256(pair.encode()).hexdigest()[:12]


def confidences_changed(old: Optional[List[float]],
                        new: Optional[List[float]]) -> bool:
    """True when confidences moved materially vs the resolved record — the
    only legitimate reason to re-ask a settled contradiction. Missing or
    degenerate data returns True (never silently suppress)."""
    if not old or not new or len(old) != 2 or len(new) != 2:
        return True
    try:
        return any(abs(float(a) - float(b)) > REOPEN_EPSILON
                   for a, b in zip(old, new))
    except (TypeError, ValueError):
        return True


class _store_lock:
    """Exclusive flock around every read-modify-write. Two processes (a
    cron cycle and a reply subscriber) share the store file; without this
    lock a concurrent write can lose an update (verifier finding)."""

    def __init__(self, path: str):
        self._path = path + ".lock"

    def __enter__(self):
        self._f = open(self._path, "a")
        if not HAVE_FLOCK:
            return self  # no-op: single-process callers stay correct
        if _sys.platform == "win32":
            _msvcrt.locking(self._f.fileno(), _msvcrt.LK_LOCK, 1)
        else:
            _fcntl.flock(self._f, _fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        if HAVE_FLOCK:
            if _sys.platform == "win32":
                try:
                    _msvcrt.locking(self._f.fileno(), _msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass  # lock already released by close
            else:
                _fcntl.flock(self._f, _fcntl.LOCK_UN)
        self._f.close()
        return False


def _load_store(path: str) -> Dict[str, Dict[str, Any]]:
    if not os.path.exists(path):
        return {"outstanding": {}, "resolved": {}, "timed_out": {}}
    with open(path) as f:
        return json.load(f)


def _save_store(path: str, store: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(store, f, indent=2)
    os.replace(tmp, path)  # atomic: a reader never sees a half-written store


def age_out_outstanding(store: Dict[str, Any]) -> int:
    """Move outstanding questions older than OUTSTANDING_MAX_AGE_DAYS into
    'timed_out' (preserved with provenance — layer, never delete). Returns
    the count moved. Caller must hold the store lock."""
    cutoff = time.time() - OUTSTANDING_MAX_AGE_DAYS * 86400
    moved = 0
    for cid in list(store.get("outstanding", {})):
        rec = store["outstanding"][cid]
        try:
            asked = datetime.strptime(
                rec.get("asked_at", ""), "%Y-%m-%dT%H:%M:%S").timestamp()
        except (ValueError, TypeError):
            continue  # unparsable date: keep the entry, never silently drop
        if asked < cutoff:
            rec["timed_out_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            store.setdefault("timed_out", {})[cid] = \
                store["outstanding"].pop(cid)
            moved += 1
    return moved


class QuestionStore:
    """Outstanding/resolved question tracking with the full ask discipline.

    The caller formulates the question (it owns the domain — dream
    contradictions, task doubts, anything) and supplies:
      - cid: stable contradiction/pair id (see contradiction_id())
      - text: the question content
      - confidences: [c1, c2] for the reopen gate
      - post_fn: transport callable(body) -> bool (injectable, testable)
    """

    def __init__(self, store_path: str, to: str = DEFAULT_RESOLVER):
        self.store_path = store_path
        self.to = to

    # ---------------------------------------------------------------- ask

    def maybe_ask(self, cid: str, text: str, confidences: List[float],
                  post_fn: Callable[[Dict[str, Any]], bool],
                  question_id: str = None,
                  dream_key: str = None, sources: List[str] = None) -> Dict[str, Any]:
        """Ask about one contradiction iff (a) not outstanding and (b) not
        resolved-with-unchanged-confidence. The check, the post, and the
        record are atomic under the lock."""
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        with _store_lock(self.store_path):
            st = _load_store(self.store_path)
            age_out_outstanding(st)
            if cid in st["outstanding"]:
                return {"asked": False,
                        "reason": "question outstanding (no re-ask until resolved)"}
            prev = st["resolved"].get(cid)
            if prev is not None and not confidences_changed(
                    prev.get("confidences"), confidences):
                return {"asked": False,
                        "reason": "already resolved (confidences unchanged)"}
            qid = question_id or f"q_{cid}_{time.time_ns() % 1000000}"
            body = {
                "from": "diana",
                "to": self.to,
                "timestamp": ts,
                "content": text,
                "question_id": qid,
            }
            if not post_fn(body):
                return {"asked": False, "reason": "retry: post failed"}
            st["outstanding"][cid] = {
                "question_id": qid, "dream_key": dream_key,
                "question": text, "sources": sources or [],
                "confidences": list(confidences),
                "asked_at": ts, "to": self.to}
            _save_store(self.store_path, st)
        return {"asked": True, "question_id": qid, "contradiction_id": cid}

    # ------------------------------------------------------------ resolve

    def resolve(self, question_id: str, answer: str) -> Dict[str, Any]:
        """Record an answer: the question leaves 'outstanding' and the
        resolution (with the answer text) is kept so future cycles can
        acknowledge it and compare confidences on reopen."""
        with _store_lock(self.store_path):
            st = _load_store(self.store_path)
            cid = next((c for c, v in st["outstanding"].items()
                        if v["question_id"] == question_id), None)
            if cid is None:
                return {"resolved": False, "reason": "unknown question_id"}
            assert cid is not None  # narrowed for the type checker
            rec = st["outstanding"].pop(cid)
            rec["answer"] = answer
            rec["resolved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            st["resolved"][cid] = rec
            _save_store(self.store_path, st)
        return {"resolved": True, "contradiction_id": cid}

    # ---------------------------------------------- resolution detection

    def check_for_resolution(self, evt_from: str, evt_to: str,
                             content: str) -> Dict[str, Any]:
        """A DIRECT reply from the resolver that references an outstanding
        question resolves it. The 're <qid>:' marker is REQUIRED — a bare
        substring match could silently consume a reply that quotes the id
        while asking a real question."""
        if evt_to != "diana" or evt_from != self.to:
            return {"resolved": False, "reason": "not a direct resolver reply"}
        with _store_lock(self.store_path):
            st = _load_store(self.store_path)
            for cid, rec in list(st["outstanding"].items()):
                marker = RESOLVE_MARKER.format(qid=rec["question_id"])
                if marker in (content or ""):
                    answer = (content or "").replace(marker, "").strip()
                    rec = st["outstanding"][cid]  # still inside the lock
                    st["outstanding"].pop(cid)
                    rec["answer"] = answer
                    rec["resolved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                    st["resolved"][cid] = rec
                    _save_store(self.store_path, st)
                    return {"resolved": True, "contradiction_id": cid}
        return {"resolved": False, "reason": "no outstanding question referenced"}

    # ------------------------------------------------------------ inspect

    def snapshot(self) -> Dict[str, Any]:
        """Read-only view (no lock held afterwards): counts + entries."""
        st = _load_store(self.store_path)
        return {"outstanding": st.get("outstanding", {}),
                "resolved": st.get("resolved", {}),
                "timed_out": st.get("timed_out", {})}
