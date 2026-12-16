"""Ledger-backed memory commit shim (Diana v5 Assembly Task 3.1).

Every fusion commit and every quarantine appends ONE hash-chained record
to the Diana memory ledger, using the EXISTING fail-closed identity ledger
writer's hashing (rec_hash imported from
~/.hermes-playground/identity/ledger_write.py — hashing logic is NOT
duplicated here).

Ledger file:
- DIANA_LEDGER_PATH env var overrides; default ~/.diana_v3/memory_ledger.jsonl.
- Design note (surfaced for lee, CANONICAL.md Task 3.1): memory-commit
  records go to this Diana-side ledger rather than the identity
  value_ledger.jsonl — dream cycles would flood the identity value ledger;
  the chain semantics (fail-closed, rec_hash, prev_hash linkage) are
  identical via the imported writer.

Record shape (one JSON object per line):
    {"seq": N, "prev_hash": ..., "date": ISO, "type": "memory-commit",
     "kind": "fusion_commit"|"quarantine"|..., "provenance": {...},
     "hash": ...}

Fail closed: append verifies the whole chain before writing; a broken or
tampered line raises LedgerChainError and NOTHING is appended.
"""
import importlib.util
import hashlib
import json
import os
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

# Portability (2026-12-15): the ledger writer is family-coupled BY DESIGN
# (hashing logic is NOT duplicated — see module docstring). Resolution order:
#   1. DIANA_LEDGER_WRITER env override
#   2. the family identity writer, if present on this machine
#   3. inline standalone fallback (same rec_hash contract), flagged via
#      STANDALONE_MODE so family deployments never silently switch hashers.
LEDGER_WRITER_FAMILY_PATH = "/home/lee/.hermes-playground/identity/ledger_write.py"
STANDALONE_MODE = False
GENESIS = "0" * 64

_lock = threading.Lock()
_writer = None


def _standalone_rec_hash(rec: Dict[str, Any]) -> str:
    """Standalone fallback: identical contract to the family writer's
    rec_hash — sha256 over canonical JSON (sort_keys, ensure_ascii=False)
    of the record minus its 'hash' key. Standalone deployments only."""
    r = {k: v for k, v in rec.items() if k != "hash"}
    return hashlib.sha256(
        json.dumps(r, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _rec_hash(rec: Dict[str, Any]):
    """Delegate to the identity ledger writer — no duplicated hashing.
    Falls back to the inline standalone hasher only when the family
    writer is absent (public standalone machines)."""
    global _writer, STANDALONE_MODE
    if _writer is None:
        writer_path = os.environ.get("DIANA_LEDGER_WRITER")
        if not writer_path and os.path.exists(LEDGER_WRITER_FAMILY_PATH):
            writer_path = LEDGER_WRITER_FAMILY_PATH
        if writer_path and os.path.exists(writer_path):
            spec = importlib.util.spec_from_file_location(
                "diana_identity_ledger_write", writer_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _writer = mod
        else:
            if writer_path:
                print(f"ledger_commits: DIANA_LEDGER_WRITER={writer_path} "
                      "not found; falling back to standalone hashing")
            STANDALONE_MODE = True
            print("ledger_commits: family ledger writer not found; "
                  "using inline standalone hashing (STANDALONE_MODE)")
    if STANDALONE_MODE:
        return _standalone_rec_hash(rec)
    return _writer.rec_hash(rec)


class LedgerChainError(Exception):
    """Chain verification failed — ledger is fail-closed until repaired."""


def default_ledger_path() -> str:
    return (os.environ.get("DIANA_LEDGER_PATH")
            or os.path.expanduser("~/.diana_v3/memory_ledger.jsonl"))


def _read_records(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    recs: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))  # corrupt line -> fail closed
    return recs


def verify_chain(recs: List[Dict[str, Any]]) -> bool:
    """Walk the full chain: seq continuity, prev_hash links, hash integrity."""
    prev = GENESIS
    expected_seq = 1
    for r in recs:
        if r.get("seq") != expected_seq:
            raise LedgerChainError(f"seq gap: expected {expected_seq}, got {r.get('seq')}")
        if r.get("prev_hash") != prev:
            raise LedgerChainError(f"prev_hash mismatch at seq {r.get('seq')}")
        body = {k: v for k, v in r.items() if k != "hash"}
        if _rec_hash(body) != r.get("hash"):
            raise LedgerChainError(f"hash mismatch at seq {r.get('seq')}")
        prev = r["hash"]
        expected_seq += 1
    return True


def append_commit(record: Dict[str, Any],
                  ledger_path: Optional[str] = None) -> str:
    """Append one hash-chained memory-commit record. Fail closed.

    Returns the new record's hash. Raises LedgerChainError (or anything the
    filesystem raises) without appending if the existing chain is broken.
    """
    if ledger_path is None:
        ledger_path = default_ledger_path()
    with _lock:
        recs = _read_records(ledger_path)
        prev = GENESIS
        seq = 1
        if recs:
            verify_chain(recs)          # fail closed BEFORE any write
            prev = recs[-1]["hash"]
            seq = recs[-1]["seq"] + 1
        new = dict(record)
        new.setdefault("type", "memory-commit")
        new["seq"] = seq
        new["prev_hash"] = prev
        new["date"] = datetime.now().isoformat()
        new["hash"] = _rec_hash({k: v for k, v in new.items() if k != "hash"})
        os.makedirs(os.path.dirname(ledger_path) or ".", exist_ok=True)
        with open(ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(new, ensure_ascii=False, default=str) + "\n")
    return new["hash"]
