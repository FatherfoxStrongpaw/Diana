"""
Diana v5 — Transplant 1: Outcome Ledger
Ported from Diana v2 donors (earliest-version rule, diffed 2026-12-22):
  - execution/task_feedback_loop.py (Aug-23 build, qoder/kingston: typed
    PerformanceMetric / FeedbackEntry / OptimizationSuggestion schema, timestamps)
  - execution/task_feedback_loop.py (Nov-09 build, canonical: record_task_completion
    outcome shape, adaptation priority/confidence)
  - training/experience_replay.py (both builds: priority sampling + persistent store)

Graft design (plan §4.2): additive module + config flag; logs at RUN TIME from
execute_reasoning_task; verdict schema carries the aleatoric/epistemic split.
Storage: append-only JSONL, sha256 hash-chained (house value-ledger doctrine:
tamper-evident, writer fail-closed). Nothing in v3 is replaced — the CIS
LearningAccumulator keeps working side-by-side (shadow mode).
"""

import json
import os
import time
import hashlib
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional

# --- Verdict taxonomy (aleatoric vs epistemic, plan §3 hole 3) ---------------
# aleatoric   = irreducible noise in the WORLD (data ambiguity, stochastic process)
# epistemic   = uncertainty from lack of KNOWLEDGE (could be resolved by more
#               data/experience). Engines self-report what they can:
#   bayesian    -> posterior variance width        (mostly epistemic)
#   monte_carlo -> sampling std across runs       (mixed; task-dependent)
#   fuzzy       -> certainty distance from 1.0    (ambiguity = aleatoric-ish)
#   genetic     -> population fitness spread      (search-space uncertainty)
#
# Unknown components default to None (NOT 0.0) — a missing estimate must stay
# visibly missing instead of masquerading as measured certainty. The blender
# conflating "disagreement" with "ignorance" is exactly the bug this split kills.


@dataclass
class OutcomeRecord:
    """One engine run, logged at run time. The instrument the router starves without."""
    task_id: str
    engine: str
    task_type: str
    operation: str
    timestamp: float                  # epoch seconds (sortable, diff-able)
    success: bool
    quality: float                    # 0..1, engine-appropriate
    params: Dict[str, Any] = field(default_factory=dict)
    aleatoric: Optional[float] = None  # irreducible-noise estimate 0..1, None=unmeasured
    epistemic: Optional[float] = None  # knowledge-gap estimate 0..1, None=unmeasured
    provenance: str = "engine-run"     # engine-run | fusion | dream | manual | shadow
    label_source: str = "heuristic"    # heuristic (own grading) | external (verified)
    memory_key: Optional[str] = None   # link to the v3 CognitiveState store
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['iso'] = datetime.fromtimestamp(
            self.timestamp, __import__('datetime').timezone.utc).isoformat()
        return d


class OutcomeLedger:
    """Append-only, hash-chained outcome ledger with priority sampling.

    Donor lineage:
      record_outcome()      <- Nov TaskFeedbackLoop.record_task_completion shape
      _row_schema           <- Aug PerformanceMetric/FeedbackEntry (timestamps,
                               typed fields, dashboard aggregation)
      sample()/update_priorities() <- ExperienceReplay priority buffer
      save/load             <- Nov ExperienceReplay persistence
    """

    def __init__(self, path: str, shadow: bool = True):
        self.path = path
        self.shadow = shadow          # shadow mode: log side-by-side, never route
        self._lock = threading.Lock()
        self._rows: List[Dict[str, Any]] = []
        self._priorities: Dict[str, float] = {}  # task_id -> priority
        self._chain_head: str = ""
        self._load()
        os.makedirs(os.path.dirname(path), exist_ok=True)

    # -- persistence (fail-closed writer) -------------------------------------
    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        # root cause fix (2026-12-22, caught by the multi-writer test): a warm
        # instance's stale in-memory chain head must NOT seed re-verification —
        # the file's first row was chained against an empty head, so a warm
        # reload always mismatched row 0, broke early, and never adopted
        # another writer's rows. Reset to the file's own ground truth.
        self._chain_head = ""
        self._rows = []
        self._priorities = {}
        try:
            with open(self.path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    prev = row.pop('_prev_sha', '')
                    sha = row.pop('_sha', '')
                    payload = json.dumps(row, sort_keys=True)
                    expect = hashlib.sha256((self._chain_head + payload).encode()).hexdigest()
                    if sha != expect:
                        # chain broken: keep everything BEFORE this row, stop
                        break
                    self._chain_head = sha
                    self._rows.append(row)
                    self._priorities[row['task_id']] = max(
                        self._priorities.get(row['task_id'], 0.0), row.get('quality', 0.0))
        except (json.JSONDecodeError, KeyError, OSError):
            # corrupt tail: the verified prefix stays; the break above stops at
            # the first bad link, so partial-file recovery is automatic
            pass
        try:
            self._known_size = os.path.getsize(self.path) if os.path.exists(self.path) else 0
        except OSError:
            self._known_size = -1

    def record(self, rec: OutcomeRecord) -> str:
        """Append one outcome. Returns its chain sha (the receipt)."""
        row = rec.to_dict()
        with self._lock:
            # multi-writer sync: another process (dream-cycle cron vs the
            # long-lived subscriber) may have appended since our last write.
            # A stale in-memory chain head would fork the chain and _load()
            # would stop verifying at the fork. Re-sync before every append.
            try:
                if os.path.exists(self.path) and \
                        os.path.getsize(self.path) != getattr(self, '_known_size', -1):
                    self._load()
            except OSError:
                pass
            payload = json.dumps(row, sort_keys=True)
            sha = hashlib.sha256((self._chain_head + payload).encode()).hexdigest()
            out = json.dumps({'_prev_sha': self._chain_head, '_sha': sha, **row})
            # append-only: a single small line appended with O_APPEND + fsync is
            # atomic on Linux; tmp+os.replace would TRUNCATE prior history
            # (found by test_append_and_chain_integrity, 2026-12-22)
            with open(self.path, 'a') as f:
                f.write(out + '\n')
                f.flush()
                os.fsync(f.fileno())
            self._chain_head = sha
            self._rows.append(row)
            try:
                self._known_size = os.path.getsize(self.path)
            except OSError:
                pass
            self._priorities[rec.task_id] = max(
                self._priorities.get(rec.task_id, 0.0), rec.quality)
        return sha

    def mark_external(self, task_id: str, verifier: str = "family",
                      verdict: str = "confirmed") -> bool:
        """Externally verify a task's outcome (family verdict, bus-confirmed
        result). History is NEVER rewritten — the upgrade is itself a new
        chained row referencing the original, so the hash chain stays
        append-only and tamper-evident (house doctrine)."""
        with self._lock:
            try:
                if os.path.exists(self.path) and \
                        os.path.getsize(self.path) != getattr(self, '_known_size', -1):
                    self._load()
            except OSError:
                pass
            known = any(r.get('task_id') == task_id and
                        r.get('operation') != 'label_upgrade'
                        for r in self._rows)
            if not known:
                return False  # fail-closed: no such un-upgraded task
            row = {
                'task_id': task_id,
                'engine': 'ledger',
                'task_type': 'label_upgrade',
                'operation': 'label_upgrade',
                'timestamp': time.time(),
                'success': True,
                'quality': 1.0,
                'params': {},
                'aleatoric': None,
                'epistemic': None,
                'provenance': 'external',
                'label_source': 'external',
                'upgrades_task': task_id,
                'verifier': verifier,
                'verdict': verdict,
                'memory_key': None,
                'notes': f'externally verified by {verifier}',
            }
            payload = json.dumps(row, sort_keys=True)
            sha = hashlib.sha256((self._chain_head + payload).encode()).hexdigest()
            out = json.dumps({'_prev_sha': self._chain_head, '_sha': sha, **row})
            with open(self.path, 'a') as f:
                f.write(out + '\n')
                f.flush()
                os.fsync(f.fileno())
            self._chain_head = sha
            self._rows.append(row)
            try:
                self._known_size = os.path.getsize(self.path)
            except OSError:
                pass
        return True

    # -- router-facing reads ---------------------------------------------------
    def engine_quality(self, engine: str, last_n: int = 20) -> Optional[float]:
        """Mean quality of an engine's last N runs. None = no data (never fake a prior)."""
        q = [r['quality'] for r in self._rows if r['engine'] == engine][-last_n:]
        return sum(q) / len(q) if q else None

    def task_history(self, task_type: str, top_k: int = 5) -> List[Dict[str, Any]]:
        hits = [r for r in self._rows if r['task_type'] == task_type]
        return hits[-top_k:]

    def uncertainty_profile(self, engine: str) -> Dict[str, Any]:
        """Mean aleatoric vs epistemic for an engine (None fields excluded)."""
        rows = [r for r in self._rows if r['engine'] == engine]
        ale = [r['aleatoric'] for r in rows if r['aleatoric'] is not None]
        epi = [r['epistemic'] for r in rows if r['epistemic'] is not None]
        return {
            'engine': engine,
            'n': len(rows),
            'aleatoric_mean': sum(ale) / len(ale) if ale else None,
            'epistemic_mean': sum(epi) / len(epi) if epi else None,
            'quality_mean': self.engine_quality(engine),
        }

    # -- replay-buffer donor APIs ----------------------------------------------
    def sample(self, batch_size: int = 8, task_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Priority-weighted sample (ExperienceReplay donor)."""
        import random
        pool = [r for r in self._rows if task_type is None or r['task_type'] == task_type]
        if not pool:
            return []
        weights = [self._priorities.get(r['task_id'], 0.1) + 0.05 for r in pool]
        # with-replacement sampling (standard replay-buffer semantics): the
        # batch size is honored even when the buffer is small
        return random.choices(pool, weights=weights, k=batch_size)

    def dashboard(self) -> Dict[str, Any]:
        """Aug donor's get_performance_dashboard, ledger-flavored."""
        by_engine: Dict[str, List[float]] = {}
        for r in self._rows:
            by_engine.setdefault(r['engine'], []).append(r['quality'])
        return {
            'total_runs': len(self._rows),
            'distinct_tasks': len(self._priorities),
            'chain_head': self._chain_head[:16],
            'shadow': self.shadow,
            'engines': {e: {'runs': len(v), 'quality_mean': sum(v) / len(v)}
                        for e, v in by_engine.items()},
        }

    # -- bridging helper: derive the split from engine-native signals ----------
    @staticmethod
    def uncertainty_from_engine(engine: str, result: Any) -> (Optional[float], Optional[float]):
        """Best-effort aleatoric/epistemic extraction from a raw engine result.

        Returns (aleatoric, epistemic); None = this engine doesn't measure it.
        Never guesses — absent signal stays absent.
        """
        try:
            if engine == 'monte_carlo':
                # SimulationResult: sample std = world noise; iterations bound knowledge
                std = getattr(result, 'std', None)
                return (min(std, 1.0) if std is not None else None, None)
            if engine == 'bayesian':
                post = getattr(result, 'posterior', None)
                if post is not None and hasattr(post, 'variance'):
                    var = float(post.variance())
                    return (None, min(var, 1.0))
                if isinstance(result, dict) and 'posterior_var' in result:
                    return (None, min(float(result['posterior_var']), 1.0))
            if engine == 'fuzzy':
                cert = getattr(result, 'certainty', None)
                if cert is None and isinstance(result, dict):
                    cert = result.get('certainty')
                if cert is not None:
                    return (min(abs(1.0 - float(cert)), 1.0), None)
            if engine == 'genetic':
                spread = getattr(result, 'fitness_spread', None)
                if spread is not None:
                    return (min(spread, 1.0), None)
        except Exception:
            pass
        return (None, None)
