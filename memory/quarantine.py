"""Quarantine-not-destroy sidecar (Diana v5 Assembly Task 2.1).

Vixen doctrine applied to Diana's memory layer: low-confidence or discarded
dream/fusion states go to a sidecar with PROVENANCE INTACT — they are never
silently blended into canonical state, and never silently deleted.

Append-only JSONL: one JSON object per line:
    {"quarantined_at": iso, "reason": str, "provenance": {...}, "state": {...}}

This is the structural fix for the dual-state near-tie wound (2026-11-25/26
dream-blender saga): below-threshold states are preserved as data-need flags
instead of being averaged away.
"""
import json
import os
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional


class QuarantineStore:
    """Append-only quarantine sidecar. Thread-safe, lazy file creation."""

    def __init__(self, path: Optional[str] = None,
                 ledger_path: Optional[str] = None):
        if path is None:
            path = os.path.expanduser("~/.diana_v3/quarantine.jsonl")
        self.path = str(path)
        self.ledger_path = ledger_path  # None -> ledger_commits default
        self._lock = threading.Lock()

    def quarantine(self, state: Any, reason: str,
                   provenance: Optional[Dict[str, Any]] = None) -> bool:
        """Quarantine a state with reason + provenance. Never touches the
        source store — the caller passes the state object; we serialize a copy.

        Task 3.1: also appends a hash-chained ledger record (fail-closed on
        the chain, but the sidecar line itself is the safety artifact — if
        the ledger write fails, the quarantine still lands and the failure
        is surfaced in the entry's ledger_error field, never silently)."""
        from memory.ledger_commits import append_commit
        entry = {
            "quarantined_at": datetime.now().isoformat(),
            "reason": reason,
            "provenance": provenance or {},
            "state": state,
        }
        try:
            append_commit({
                "kind": "quarantine",
                "provenance": {"reason": reason, "module": "fusion_quarantine",
                               **(provenance or {})},
                "state_ref": state if isinstance(state, (str, int, float)) else None,
            }, ledger_path=self.ledger_path)
        except Exception as e:  # noqa: BLE001 — surface, never silently drop
            # The sidecar line is the safety artifact: it still lands, with
            # the ledger failure recorded inside it.
            entry["ledger_error"] = f"{type(e).__name__}: {e}"
        line = json.dumps(entry, default=str)
        with self._lock:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        return True

    def list_entries(self) -> List[Dict[str, Any]]:
        """Read back all quarantined entries (verbatim round-trip)."""
        if not os.path.exists(self.path):
            return []
        entries: List[Dict[str, Any]] = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        # Never silently drop: preserve corrupt lines verbatim
                        entries.append({"corrupt_line": line})
        return entries
