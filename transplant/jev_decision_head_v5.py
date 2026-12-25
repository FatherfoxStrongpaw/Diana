"""jev_decision_head_v5 — Jev engine-selection head, label-source corrected.

The Jev premise (lee, 2026-12-22): pick engines by remembered outcomes.
The correction (same morning): Diana's ledger quality values are graded
by her own _estimate_quality heuristic — the weak link being replaced —
so training on them as-is only baptizes biases into weights.

This module is the corrected instrument:
- rows are classified by label source; heuristic-graded rows are never
  trained on until externally verified (downstream task success, family
  verdict, bus-confirmed result)
- the trainability verdict is honest: no external rows -> "not trainable
  yet" (None + a report), never a fabricated score
- when enough external rows exist it produces SHADOW-mode reliability
  scores per (task_type, engine). Shadow only: it never routes engine
  selection (lee-gated).

External verification hook: a row is externally labeled when it carries
"external" in label_source. The ledger shim will grow that field when a
downstream verdict arrives (family reply, bus-confirmed task result);
until then every row is heuristic-graded by definition.
"""

import json
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

MIN_EXTERNAL_ROWS = 20  # below this, honest answer is "not trainable yet"


def load_ledger(path: str) -> List[Dict[str, Any]]:
    rows = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # a torn tail line must not poison the dataset
    except FileNotFoundError:
        return []
    # apply external label upgrades: history is append-only, so an
    # upgrade row (operation=label_upgrade) marks its base row external
    upgraded = {r["upgrades_task"] for r in rows
                if r.get("operation") == "label_upgrade"
                and r.get("label_source") == "external"}
    for r in rows:
        if r.get("task_id") in upgraded and \
                r.get("operation") != "label_upgrade":
            r["label_source"] = "external"
    return rows


def _label_source(row: Dict[str, Any]) -> str:
    """Rows lacking label_source (pre-P3 schema) are heuristic-graded by
    definition — that is how quality lands in them today. Externally
    verified rows split into tiers: family verdicts (a family box) vs
    consensus (Diana's own 4-engine agreement — still self-evidence,
    kept visible per lee's ruling 2026-12-22)."""
    ls = row.get("label_source")
    if ls == "external" or row.get("external_verification") is True:
        verifier = (row.get("verifier") or "").lower()
        if verifier.startswith("self-") or verifier == "consensus":
            return "consensus"
        return "external"
    return ls if ls else "heuristic"


class JevDecisionHead:
    """Shadow-mode engine-reliability head. Family + consensus rows only
    (heuristic self-grades never train); tier mix always reported."""

    def __init__(self, stats: Dict[str, Dict[str, Counter]],
                 label_mix: Dict[str, int]):
        self._stats = stats  # task_type -> engine -> Counter(outcomes)
        self._label_mix = label_mix

    # ------------------------------------------------------------------
    # training (with the refusal that is the whole point)
    # ------------------------------------------------------------------

    @classmethod
    def train(cls, rows: List[Dict[str, Any]]) -> Optional["JevDecisionHead"]:
        tiers = Counter(_label_source(r) for r in rows)
        trainable = [r for r in rows if _label_source(r) in ("external",
                                                             "consensus")]
        if len(trainable) < MIN_EXTERNAL_ROWS:
            return None  # honest refusal: not trainable yet
        stats: Dict[str, Dict[str, Counter]] = defaultdict(dict)
        for r in trainable:
            tt, eng = r.get("task_type", "?"), r.get("engine", "?")
            outcome = "success" if r.get("success") else "failure"
            stats[tt].setdefault(eng, Counter())[outcome] += 1
        return cls(dict(stats),
                   {"external": tiers.get("external", 0),
                    "consensus": tiers.get("consensus", 0),
                    "heuristic": tiers.get("heuristic", 0)})

    def was_trained_on_external_only(self) -> bool:
        return True  # by construction: train() refuses heuristic rows

    def label_mix(self) -> Dict[str, int]:
        return dict(self._label_mix)

    def self_label_share(self) -> float:
        """Share of trained rows that are Diana's OWN consensus (not
        family). High share = the head is mostly listening to herself —
        always visible, never hidden (baptized-bias guard)."""
        total = sum(self._label_mix.get(k, 0)
                    for k in ("external", "consensus"))
        if total == 0:
            return 0.0
        return self._label_mix.get("consensus", 0) / total

    def external_counts(self) -> Dict[str, int]:
        c: Counter = Counter()
        for engines in self._stats.values():
            for eng, outcomes in engines.items():
                c[eng] += sum(outcomes.values())
        return dict(c)

    # ------------------------------------------------------------------
    # shadow recommendation (never routes)
    # ------------------------------------------------------------------

    def recommend(self, task_type: str) -> Dict[str, Any]:
        engines = self._stats.get(task_type, {})
        ranked = []
        for eng, outcomes in engines.items():
            s, f = outcomes.get("success", 0), outcomes.get("failure", 0)
            n = s + f
            # Laplace-smoothed reliability; n kept for confidence display
            ranked.append({"engine": eng,
                           "reliability": round((s + 1) / (n + 2), 4),
                           "n": n})
        ranked.sort(key=lambda r: (-r["reliability"], -r["n"]))
        return {"mode": "shadow", "task_type": task_type,
                "ranked": ranked,
                "note": ("shadow only — never routes engine selection "
                         "(lee-gated)")}

    # ------------------------------------------------------------------
    # data instrument (how many rows are waiting, per source)
    # ------------------------------------------------------------------

    @staticmethod
    def instrument(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        sources = Counter(_label_source(r) for r in rows)
        return {
            "total": len(rows),
            "heuristic": sources.get("heuristic", 0),
            "external": sources.get("external", 0),
            "consensus": sources.get("consensus", 0),
            "trainable_now": (sources.get("external", 0)
                              + sources.get("consensus", 0))
            >= MIN_EXTERNAL_ROWS,
            "min_external_required": MIN_EXTERNAL_ROWS,
        }
