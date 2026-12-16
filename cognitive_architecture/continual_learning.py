"""Continual-learning engine (CIS) for Diana v3.

Extracted from orchestrator.py (FoxCore audit 2026-12-16, extraction step 1):
LearningAccumulator is the memory-of-outcomes organ — it records engine
outcomes, computes flat and task-type-conditioned reliability, and adapts
future engine selections from remembered success. It is NOT dispatch logic;
it lives here so orchestrator.py stays a router, not a monolith.

Neuro-symbolic path unchanged: when the hypergraph-xLSTM integration is
available, outcomes are stored as hypergraph nodes with xLSTM embeddings
for similarity-based recall; flat list tracking is the fallback.
"""
import json
import os
import logging
import random
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

import numpy as np

from selection import EngineSelection

logger = logging.getLogger(__name__)

# Import hypergraph-xLSTM integration for neuro-symbolic learning
# (same guarded pattern orchestrator.py used before the extraction)
try:
    from hypergraph_xlstm_integration import HypergraphxLSTMIntegration
    from hypergraph_memory import HyperedgeType
    _NEURO_SYMBOLIC_LEARNING = True
except ImportError:
    _NEURO_SYMBOLIC_LEARNING = False
    HypergraphxLSTMIntegration = None


class LearningAccumulator:
    """Tracks what worked and feeds learnings back through xLSTM memory.

    NEURO-SYMBOLIC LEARNING: When the hypergraph-xLSTM integration is
    available, task outcomes are stored as hypergraph nodes with xLSTM
    embeddings. This enables similarity-based recall of past outcomes
    ("last time I saw a similar task, which engine worked?") instead
    of just flat success-rate averaging.

    Falls back to flat list tracking when the integration is unavailable.
    """

    def __init__(self, use_neuro_symbolic: bool = True):
        # Minimum outcomes before flat reliability is trusted over the prior
        self.MIN_SAMPLES_FOR_RELIABILITY = 5
        # --- Beta-posterior state (Gemini formulation 2026-12-16, FoxCore
        # amendments: migration seeding, per-outcome decay, honest caveat) ---
        # NOTE: decayed counts are not a strict Bayesian posterior (decayed
        # "counts" are not likelihood-weighted evidence); this is the standard
        # discounting-Beta heuristic for non-stationary bandits. Documented
        # here so nobody later "discovers" it as a flaw.
        self.BETA_ALPHA0 = 1.0   # prior pseudo-successes (mean 0.5, wide)
        self.BETA_BETA0 = 1.0    # prior pseudo-failures
        self.BETA_GAMMA = 0.95   # per-outcome evidence decay
        self.BETA_WMIN = 0.01    # memory floor: evidence never decays to zero
        self.BETA_NMIN = 5       # min effective evidence before an override
        self.BETA_MARGIN = 0.08  # required margin over selection.confidence.
                                 # Recalibrated 2026-12-15: 0.15 was tuned while
                                 # the gate was UNREACHABLE (classifier emitted
                                 # constant confidence 1.0), i.e. a dead-letter
                                 # threshold never exercised. Outcome posteriors
                                 # are partial-credit-diluted (a 0.85-skill
                                 # engine's mean converges ~0.77, not 0.85), so
                                 # a live gate needs a bar the diluted mean can
                                 # actually clear. Semantics unchanged; gate
                                 # tests still pass (thin evidence holds; a
                                 # 0.95-confidence pick still holds since
                                 # mu_c <= 1.0 gives margin <= 0.02).
        self.BETA_Z = 1.0        # posterior lower-bound z-score
        # Exploration / starvation guards (2026-12-15, learning-dynamics F2/F3;
        # probe: diana_persistence_probe.py). The crater-flip rule was pure
        # exploitation: one unlucky first draw froze a 0.90-skill engine out
        # for 290 straight rounds (plays=1, estimate pinned at 0.33 vs truth
        # 0.90), and a good-enough primary starved better engines forever.
        self.MIN_EVIDENCE_FOR_EXCLUSION = 3  # outcomes a primary must have
                                             # before its mean may condemn it
        self.EXPLORATION_EPSILON = 0.15      # per-task chance to force-explore
        self.EXPLORATION_FLOOR = 12          # fallbacks below this n_eff on the
                                             # task_type may be explored — must
                                             # clear BETA_NMIN (5) by a wide
                                             # margin, else evidence caps out
                                             # before the gate's margin can
                                             # ever be met (floors must not
                                             # fight each other)
        # {(engine, task_type): [alpha_eff, beta_eff]}
        self._posterior: Dict[tuple, List[float]] = {}
        self.success_history: Dict[str, List[float]] = {
            'bayesian': [],
            'genetic': [],
            'fuzzy': [],
            'monte_carlo': []
        }
        self.task_outcomes: List[Dict[str, Any]] = []
        # Task-type conditioned reliability: {engine: {task_type: [scores]}}
        self.success_history_by_type: Dict[str, Dict[str, List[float]]] = {}
        self._outcome_counter = 0

        # Neuro-symbolic learning backend
        self.neuro_symbolic = None
        if use_neuro_symbolic and _NEURO_SYMBOLIC_LEARNING:
            try:
                self.neuro_symbolic = HypergraphxLSTMIntegration()
            except Exception as e:
                print(f"Warning: neuro-symbolic learning unavailable, using flat tracking: {e}")
                self.neuro_symbolic = None

    def record_outcome(self, engine_used: str, task_type: str, success: bool,
                      quality_score: float = 1.0, task_description: str = ""):
        """Record the outcome of a reasoning task.

        Stores in both the flat history (for quick reliability stats) and
        the hypergraph-xLSTM integration (for similarity-based recall).
        """
        # Flat tracking (always — fast path for reliability stats)
        # Failures count as 0.0 so the reliability mean actually sees them
        # (previously only successes were appended, inflating reliability).
        flat_score = quality_score if (success and quality_score > 0) else 0.0
        # Unknown engine: accept it (setdefault) rather than KeyError — the
        # orchestrator may route to an engine this organ never pre-seeded.
        # (Bug found blind by Gemini's external review 2026-12-16, verified
        # by live repro before fix; asymmetry was pre-existing.)
        self.success_history.setdefault(engine_used, []).append(flat_score)
        type_hist = (self.success_history_by_type
                     .setdefault(engine_used, {})
                     .setdefault(task_type, []))
        type_hist.append(flat_score)

        # Beta-posterior update: decay evidence toward the prior, add s/f
        # (partial credit: a 0.1-quality "win" is not a clean success)
        key = (engine_used, task_type)
        a, b = self._posterior.get(key, [self.BETA_ALPHA0, self.BETA_BETA0])
        g, w = self.BETA_GAMMA, self.BETA_WMIN
        a = self.BETA_ALPHA0 + max(w, g * (a - self.BETA_ALPHA0)) + flat_score
        b = self.BETA_BETA0 + max(w, g * (b - self.BETA_BETA0)) + (1.0 - flat_score)
        self._posterior[key] = [a, b]

        outcome = {
            'timestamp': datetime.now().isoformat(),
            'engine': engine_used,
            'task_type': task_type,
            'success': success,
            'quality': quality_score,
            'task_description': task_description
        }
        # Allocate the node id up front and carry it on the outcome dict so
        # hyperedge linking never has to reverse-engineer it from list order.
        node_id = f"outcome_{self._outcome_counter}"
        self._outcome_counter += 1
        outcome['outcome_id'] = node_id
        self.task_outcomes.append(outcome)

        # Neuro-symbolic path: store in hypergraph with xLSTM embedding
        if self.neuro_symbolic is not None:
            try:

                content = f"{task_type}:{task_description}:{engine_used}:{'success' if success else 'fail'}:{quality_score:.2f}"
                metadata = {
                    'engine': engine_used,
                    'task_type': task_type,
                    'success': success,
                    'quality': quality_score,
                    'task_description': task_description
                }

                self.neuro_symbolic.add_knowledge(
                    node_id=node_id,
                    content=content,
                    metadata=metadata
                )

                # Link outcomes of the same task type with hyperedges
                # Find existing outcomes with same task_type
                for prev_outcome in self.task_outcomes[-10:-1]:  # last 10, skip self
                    if prev_outcome['task_type'] == task_type:
                        prev_id = prev_outcome.get('outcome_id')
                        if prev_id is None:
                            continue  # legacy outcome recorded before id tracking
                        edge_id = f"edge_{node_id}_{prev_id}"
                        try:
                            self.neuro_symbolic.hypergraph.add_hyperedge(
                                edge_id=edge_id,
                                nodes={node_id, prev_id},
                                relationship_type=HyperedgeType.ASSOCIATIVE,
                                weight=quality_score,
                                metadata={'shared_task_type': task_type}
                            )
                        except Exception:
                            pass  # edge might already exist
            except Exception as e:
                print(f"Warning: neuro-symbolic outcome storage failed: {e}")

    def get_engine_reliability(self, engine: str) -> float:
        """Get historical reliability score for an engine (0-1)

        Recency-weighted over the last 20 outcomes. Below the minimum
        sample size the neutral prior (0.5) is returned so a couple of
        early outcomes cannot trigger thrashing fallbacks.
        """
        scores = self.success_history.get(engine, [])
        if len(scores) < self.MIN_SAMPLES_FOR_RELIABILITY:
            return 0.5  # neutral prior (insufficient evidence)
        recent = scores[-20:]  # last 20 outcomes
        weights = np.exp(np.linspace(-2.0, 0.0, len(recent)))
        return float(np.average(recent, weights=weights))

    def _posterior_stats(self, engine: str, task_type: str):
        """Decayed Beta posterior (mean, std, effective evidence) for
        (engine, task_type). Falls back to None when no evidence exists."""
        ab = self._posterior.get((engine, task_type))
        if ab is None:
            return None
        a, b = ab
        n = a + b
        mean = a / n
        var = (a * b) / (n * n * (n + 1.0))
        n_eff = (a - self.BETA_ALPHA0) + (b - self.BETA_BETA0)
        return mean, var ** 0.5, n_eff

    def _seed_posteriors_from_history(self):
        """Migration: convert existing success_history_by_type lists into
        posterior mass so deployed states don't reset to prior on upgrade.
        Organic-vs-migrated mass is within test tolerance (0.15)."""
        for engine, by_type in self.success_history_by_type.items():
            for task_type, hist in by_type.items():
                a = self.BETA_ALPHA0 + sum(hist)
                b = self.BETA_BETA0 + sum(1.0 - s for s in hist)
                self._posterior[(engine, task_type)] = [a, b]

    def get_engine_reliability_for_task(self, engine: str, task_type: str) -> float:
        """Task-type conditioned reliability (0-1) — decayed Beta posterior
        mean (upgrade 2026-12-16: was a recency-weighted flat average with a
        hard N=5 cliff; now smooth uncertainty shrinkage toward the prior).
        Falls back to engine-wide flat reliability when no posterior exists."""
        stats = self._posterior_stats(engine, task_type)
        if stats is None:
            return self.get_engine_reliability(engine)
        return float(stats[0])

    def find_similar_outcomes(self, task_description: str, task_type: str,
                              top_k: int = 5) -> List[Dict[str, Any]]:
        """Find similar past task outcomes using neural similarity.

        This is the neuro-symbolic recall path: the task description is
        encoded through xLSTM and compared against stored outcome embeddings.
        Returns the most similar past outcomes with their engine + success info.
        """
        if self.neuro_symbolic is None:
            # Fallback: return flat history for this task type
            return [o for o in self.task_outcomes if o['task_type'] == task_type][-top_k:]

        try:
            # Query the hypergraph directly for nodes with matching task_type
            # and use xLSTM similarity for ranking
            results = self.neuro_symbolic.query_dual_memory(task_description)

            similar = []

            # Get metadata from the actual result shape. query_dual_memory
            # returns {source, score, data} entries — there is no 'key' field
            # (root fix 2026-11-25: the old code read r['key'], which never
            # existed, so every neural hit came back 'unknown').
            for r in results.get('combined', [])[:top_k]:
                data = r.get('data', {}) or {}
                if r.get('source') == 'xlstm':
                    meta = data.get('metadata', {}) or {}
                else:
                    # hypergraph-sourced: look the node up for metadata
                    key = data.get('key', '') or data.get('id', '')
                    meta = {}
                    if key in self.neuro_symbolic.hypergraph.nodes:
                        meta = self.neuro_symbolic.hypergraph.nodes[key].metadata or {}
                    if not meta:
                        meta = data.get('metadata', {}) or {}

                similar.append({
                    'engine': meta.get('engine', 'unknown'),
                    'task_type': meta.get('task_type', 'unknown'),
                    'success': meta.get('success', False),
                    'quality': meta.get('quality', 0.5),
                    'similarity': r.get('score', 0.0)
                })

            # If hypergraph didn't have enough, supplement with flat history
            if len(similar) < top_k:
                for o in self.task_outcomes:
                    if o['task_type'] == task_type:
                        similar.append({
                            'engine': o['engine'],
                            'task_type': o['task_type'],
                            'success': o['success'],
                            'quality': o.get('quality', 1.0),
                            # flat supplements carry a modest fixed similarity —
                            # missing this key crashed the weighting loop in
                            # adapt_selection whenever neural hits < top_k
                            # (latent crash found by the margin-gate tests,
                            # 2026-12-16)
                            'similarity': 0.5,
                        })
                        if len(similar) >= top_k:
                            break

            return similar[:top_k]
        except Exception as e:
            print(f"Warning: neuro-symbolic recall failed: {e}")
            return [o for o in self.task_outcomes if o['task_type'] == task_type][-top_k:]

    def adapt_selection(self, selection: EngineSelection, task_type: str,
                       task_description: str = "") -> EngineSelection:
        """Adjust engine selection based on historical performance.

        NEURO-SYMBOLIC ADAPTATION: Queries the hypergraph for similar past
        tasks, checks which engines succeeded on similar tasks, and adjusts
        the selection accordingly. Falls back to flat reliability tracking.
        """
        # --- NEURAL PATH: check similar past outcomes ---
        if self.neuro_symbolic is not None and task_description:
            similar = self.find_similar_outcomes(task_description, task_type)
            if similar:
                # Weight engines by similarity * success * quality
                engine_scores: Dict[str, float] = {}
                for s in similar:
                    eng = s['engine']
                    score = s['similarity'] * (1.0 if s['success'] else 0.0) * s['quality']
                    engine_scores[eng] = engine_scores.get(eng, 0) + score

                if engine_scores:
                    # F1c (2026-12-15): candidate pool = similarity-surfaced
                    # engines UNION the selection's own fallback_engines. The
                    # recall window (top-5 similar outcomes) starves sporadic
                    # engines — an under-played better engine often never
                    # surfaces in it, so the gate never saw it even with
                    # sufficient posterior evidence (0 neural fires across two
                    # 300/600-round probes). The fallback list is the
                    # classifier's own type-conditioned nomination: no recall
                    # bias. Union, dedupe, gate-check each; same three
                    # conditions, first clear wins; ordering advisory.
                    cand_pool = []
                    for cand, _s in sorted(engine_scores.items(),
                                           key=lambda kv: kv[1], reverse=True):
                        cand_pool.append(cand)
                    for cand in selection.fallback_engines:
                        if cand not in cand_pool:
                            cand_pool.append(cand)
                    prim_stats = self._posterior_stats(
                        selection.primary_engine, task_type)
                    mu_p = prim_stats[0] if prim_stats else 0.5
                    for best_neural in cand_pool:
                        if best_neural == selection.primary_engine:
                            continue
                        cand_stats = self._posterior_stats(best_neural, task_type)
                        if cand_stats is not None:
                            mu_c, sig_c, n_eff = cand_stats
                            lb_c = mu_c - self.BETA_Z * sig_c
                            if (n_eff >= self.BETA_NMIN
                                    and lb_c > mu_p
                                    and mu_c - selection.confidence >= self.BETA_MARGIN):
                                # Advisory confidence shrinks with posterior uncertainty
                                certainty = 1.0 - sig_c
                                conf = selection.confidence + self.BETA_MARGIN * certainty
                                return EngineSelection(
                                    primary_engine=best_neural,
                                    rationale=f"Neural adaptation (posterior): similar tasks succeeded with {best_neural} (mu={mu_c:.2f}, sigma={sig_c:.2f}, n_eff={n_eff:.1f})",
                                    confidence=min(conf, 0.99),
                                    fallback_engines=[e for e in selection.fallback_engines if e != best_neural] + [selection.primary_engine],
                                    params_override=selection.params_override
                                )

        # --- SYMBOLIC FALLBACK: flat reliability tracking ---
        reliability = self.get_engine_reliability_for_task(
            selection.primary_engine, task_type)

        if reliability < 0.4 and selection.fallback_engines:
            # Starvation guard (F2, 2026-12-15): a thin-evidence engine has
            # not EARNED condemnation on its mean alone — one unlucky draw
            # used to freeze a strong engine out permanently. Let it play;
            # the evidence will out (or the floor passes and the flip fires).
            stats = self._posterior_stats(selection.primary_engine, task_type)
            n_eff = stats[2] if stats else 0.0
            if n_eff < self.MIN_EVIDENCE_FOR_EXCLUSION:
                return EngineSelection(
                    primary_engine=selection.primary_engine,
                    rationale=(f"hold (evidence floor): {selection.primary_engine} "
                               f"reliability={reliability:.2f} but n_eff={n_eff:.0f} "
                               f"< {self.MIN_EVIDENCE_FOR_EXCLUSION} on {task_type}"),
                    confidence=selection.confidence,
                    fallback_engines=selection.fallback_engines,
                    params_override=selection.params_override)
            # Primary engine has been unreliable with real evidence, try fallback
            # Type-conditioned fallback pick (2026-12-15): was ENGINE-WIDE
            # reliability — on classification, a cratered bayesian flipped to
            # monte_carlo (strong elsewhere, truth 0.40 HERE) over fuzzy
            # (truth 0.85, thin evidence). The module computes
            # task-type-conditioned reliability; the crater flip must use it.
            best_fallback = max(
                selection.fallback_engines,
                key=lambda e: self.get_engine_reliability_for_task(e, task_type)
            )
            return EngineSelection(
                primary_engine=best_fallback,
                rationale=f"Adapted from {selection.primary_engine} (reliability={reliability:.2f})",
                confidence=selection.confidence * 0.8,
                fallback_engines=[e for e in selection.fallback_engines if e != best_fallback] + [selection.primary_engine],
                params_override=selection.params_override
            )

        # --- EXPLORATION (F3, 2026-12-15): under-played fallbacks earn play
        # time against an established primary. Bounded: epsilon chance, only
        # while a fallback's task-type evidence sits below the floor, and
        # only once the primary itself has real evidence (an unproven primary
        # is already playing — it needs no help). This is what feeds the
        # neural gate the evidence it needs to arbitrate discovery.
        if selection.fallback_engines and random.random() < self.EXPLORATION_EPSILON:
            pstats = self._posterior_stats(selection.primary_engine, task_type)
            primary_n = pstats[2] if pstats else 0.0
            if primary_n >= self.MIN_EVIDENCE_FOR_EXCLUSION:
                def _n(e):
                    s = self._posterior_stats(e, task_type)
                    return s[2] if s else 0.0
                least_engine = min(selection.fallback_engines, key=_n)
                least_n = _n(least_engine)
                if least_n < self.EXPLORATION_FLOOR:
                    return EngineSelection(
                        primary_engine=least_engine,
                        rationale=(f"exploration: {least_engine} n_eff={least_n:.0f} "
                                   f"< {self.EXPLORATION_FLOOR:.0f} on {task_type} "
                                   f"(primary {selection.primary_engine} n={primary_n:.0f})"),
                        confidence=0.5,
                        fallback_engines=[e for e in selection.fallback_engines if e != least_engine] + [selection.primary_engine],
                        params_override=selection.params_override
                    )

        return selection


