"""
Cognitive Orchestrator - The brain of Diana v3
Decides which reasoning engine to use, routes tasks, and feeds learnings back through xLSTM memory.
"""

import sys
from pathlib import Path

# Ensure sibling modules are importable (same pattern as run_quartet_test.py)
_diana_root = str(Path(__file__).resolve().parent.parent)
for _subdir in ['memory_system', 'integration',
                'reasoning_engine/bayesian', 'reasoning_engine/genetic_algorithm',
                'reasoning_engine/fuzzy_logic', 'reasoning_engine/monte_carlo',
                'reasoning_engine/hypergraph',
                # this module's own dir: creativity_engine/consciousness_tests
                # live here and only resolved via cwd before (found when the
                # discriminator wiring tests skipped under pytest, Task 4.2)
                'cognitive_architecture']:
    if (_diana_root + '/' + _subdir) not in sys.path:
        sys.path.insert(0, _diana_root + '/' + _subdir)

import torch
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
import logging

logger = logging.getLogger(__name__)

# Import the integration system that already works
from cognitive_integration import CognitiveIntegrationSystem, CognitiveState

# Import hypergraph-xLSTM integration for neuro-symbolic learning
try:
    from hypergraph_xlstm_integration import HypergraphxLSTMIntegration
    from hypergraph_memory import HyperedgeType
    _NEURO_SYMBOLIC_LEARNING = True
except ImportError:
    _NEURO_SYMBOLIC_LEARNING = False
    HypergraphxLSTMIntegration = None

# Import creativity engine and consciousness tests
try:
    from creativity_engine import CreativityEngine
    from consciousness_tests import ConsciousnessTests
    _CREATIVITY_AVAILABLE = True
except ImportError:
    _CREATIVITY_AVAILABLE = False
    CreativityEngine = None
    ConsciousnessTests = None


@dataclass
class TaskProfile:
    """Describes what kind of task needs to be solved"""
    task_type: str  # classification, optimization, estimation, decision, prediction
    uncertainty_level: float = 0.5  # 0-1, how uncertain is the input?
    complexity: float = 0.5  # 0-1, computational budget
    requires_exploration: bool = False  # needs search space exploration?
    has_prior_knowledge: bool = False  # can we use existing beliefs?
    time_sensitive: bool = False  # needs fast response?


@dataclass
class EngineSelection:
    """Result of the orchestrator's decision process"""
    primary_engine: str  # bayesian, genetic, fuzzy, monte_carlo
    rationale: str
    confidence: float  # how confident is this selection?
    fallback_engines: List[str] = field(default_factory=list)
    params_override: Dict[str, Any] = field(default_factory=dict)


class TaskClassifier:
    """Classifies incoming tasks and maps them to the best reasoning engine"""

    # Engine capability matrix - what each engine is good at
    ENGINE_CAPABILITIES = {
        'bayesian': {
            'strengths': ['classification', 'prediction', 'decision'],
            'requires': 'prior_knowledge',
            'uncertainty_handling': 'high',  # handles uncertainty well via belief updates
            'speed': 'fast'
        },
        'genetic': {
            'strengths': ['optimization', 'exploration'],
            'requires': 'fitness_function',
            'uncertainty_handling': 'medium',
            'speed': 'slow'  # iterative evolution takes time
        },
        'fuzzy': {
            'strengths': ['decision', 'classification'],
            'requires': 'rules',
            'uncertainty_handling': 'high',  # designed for ambiguity
            'speed': 'fast'
        },
        'monte_carlo': {
            'strengths': ['estimation', 'prediction'],
            'requires': 'stochastic_process',
            'uncertainty_handling': 'very_high',  # quantifies uncertainty via sampling
            'speed': 'medium'
        }
    }

    def classify(self, task_profile: TaskProfile) -> EngineSelection:
        """Determine the best engine for this task"""
        score = {}

        for engine, caps in self.ENGINE_CAPABILITIES.items():
            engine_score = 0.0

            # Check if task type matches engine strengths
            if task_profile.task_type in caps['strengths']:
                engine_score += 0.4

            # Uncertainty handling bonus
            uncertainty_map = {
                'very_high': 1.0,
                'high': 0.8,
                'medium': 0.5,
                'low': 0.2
            }
            uncertainty_bonus = uncertainty_map.get(caps['uncertainty_handling'], 0)
            engine_score += task_profile.uncertainty_level * uncertainty_bonus * 0.3

            # Speed consideration for time-sensitive tasks
            if task_profile.time_sensitive:
                speed_map = {'fast': 0.2, 'medium': 0.1, 'slow': -0.1}
                engine_score += speed_map.get(caps['speed'], 0)

            # Exploration bonus for genetic algorithm
            if engine == 'genetic' and task_profile.requires_exploration:
                engine_score += 0.3

            # Prior knowledge bonus for bayesian
            if engine == 'bayesian' and task_profile.has_prior_knowledge:
                engine_score += 0.2

            score[engine] = engine_score

        # Sort by score descending
        ranked = sorted(score.items(), key=lambda x: x[1], reverse=True)
        primary = ranked[0][0]
        confidence = max(ranked[0][1], 0.5) / max(max(score.values()), 0.1)

        return EngineSelection(
            primary_engine=primary,
            rationale=f"Scored {confidence:.2f} for {task_profile.task_type}",
            confidence=min(confidence, 1.0),
            fallback_engines=[e[0] for e in ranked[1:]]
        )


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
        self.success_history[engine_used].append(flat_score)
        type_hist = (self.success_history_by_type
                     .setdefault(engine_used, {})
                     .setdefault(task_type, []))
        type_hist.append(flat_score)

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

    def get_engine_reliability_for_task(self, engine: str, task_type: str) -> float:
        """Task-type conditioned reliability (0-1).

        Falls back to the engine-wide reliability until enough outcomes
        exist for this specific (engine, task_type) pair.
        """
        hist = self.success_history_by_type.get(engine, {}).get(task_type, [])
        if len(hist) < 3:
            return self.get_engine_reliability(engine)
        recent = hist[-20:]
        weights = np.exp(np.linspace(-2.0, 0.0, len(recent)))
        return float(np.average(recent, weights=weights))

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
                            'quality': o['quality'],
                            'similarity': 0.0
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
                    best_neural = max(engine_scores, key=engine_scores.get)
                    neural_score = engine_scores[best_neural]

                    # If neural evidence strongly favors a different engine
                    if best_neural != selection.primary_engine and neural_score > 0.3:
                        return EngineSelection(
                            primary_engine=best_neural,
                            rationale=f"Neural adaptation: similar tasks succeeded with {best_neural} (score={neural_score:.2f})",
                            confidence=selection.confidence * 0.9,
                            fallback_engines=[e for e in selection.fallback_engines if e != best_neural] + [selection.primary_engine],
                            params_override=selection.params_override
                        )

        # --- SYMBOLIC FALLBACK: flat reliability tracking ---
        reliability = self.get_engine_reliability_for_task(
            selection.primary_engine, task_type)

        if reliability < 0.4 and selection.fallback_engines:
            # Primary engine has been unreliable, try fallback
            best_fallback = max(
                selection.fallback_engines,
                key=lambda e: self.get_engine_reliability(e)
            )
            return EngineSelection(
                primary_engine=best_fallback,
                rationale=f"Adapted from {selection.primary_engine} (reliability={reliability:.2f})",
                confidence=selection.confidence * 0.8,
                fallback_engines=[e for e in selection.fallback_engines if e != best_fallback] + [selection.primary_engine],
                params_override=selection.params_override
            )

        return selection


class CognitiveOrchestrator:
    """
    Main orchestration brain for Diana v3.
    
    Takes a task, decides which reasoning engine to use, executes it,
    learns from the outcome, and stores everything in xLSTM memory.
    """

    def __init__(self, memory_dir: str = None,
                 checkpoint_dir: str = None):
        # Default to /tmp/diana_v3/ — no hardcoded /a0/ paths
        if memory_dir is None:
            memory_dir = '/tmp/diana_v3/memory'
        if checkpoint_dir is None:
            checkpoint_dir = '/tmp/diana_v3/checkpoints'
        self.integration = CognitiveIntegrationSystem(
            memory_dir=memory_dir,
            checkpoint_dir=checkpoint_dir
        )
        self.classifier = TaskClassifier()
        self.learner = LearningAccumulator()

        # Creativity engine — Thaler's neural tickling on the real xLSTM
        self.creativity_engine = None
        if _CREATIVITY_AVAILABLE:
            try:
                self.creativity_engine = CreativityEngine(
                    xlstm_model=self.integration.memory_system,
                    fuzzy_processor=self.integration.fuzzy_logic
                )
            except Exception as e:
                print(f"Warning: creativity engine unavailable: {e}")

        # Consciousness tests — real pattern discrimination, temporal awareness, self-reflection
        self.consciousness = None
        if _CREATIVITY_AVAILABLE:
            try:
                self.consciousness = ConsciousnessTests(
                    xlstm_model=self.integration.memory_system,
                    fuzzy_processor=self.integration.fuzzy_logic
                )
            except Exception as e:
                print(f"Warning: consciousness tests unavailable: {e}")

        # Active session tracking
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.tasks_processed = 0
        self.last_selection: Optional[EngineSelection] = None
        self.last_consciousness_report: Optional[Dict[str, Any]] = None

        # Governance hooks (Diana v5 Assembly Task 1.6) — fail-open by design:
        # a governance failure logs and continues, it never blocks the
        # cognitive path. Exception: the fail_safe gate on irreversible
        # actions, whose verdict is always surfaced in governance_events.
        self._governance_hooks = {}
        self.governance_events: list = []
        self._init_governance_hooks()

        # Discriminator (Diana v5 Assembly Task 4.2) — the GANN fifth element
        # scoring creative proposals in the propose–verify–refine loop.
        # Fail-open: unavailable checkpoint = scoring disabled, path untouched.
        self._discriminator = self._load_discriminator()
        self.discriminator_trace: list = []
        self._discriminator_threshold = 0.5

    def _load_discriminator(self):
        """Load the Task 4.1 discriminator checkpoint; None if unavailable."""
        try:
            import torch as _torch
            from reasoning_engine.adversarial.discriminator import Discriminator
            ckpt = Path(__file__).resolve().parent.parent / \
                "reasoning_engine" / "adversarial" / "discriminator.pt"
            if not ckpt.exists():
                return None
            disc = Discriminator()
            state = _torch.load(str(ckpt), map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            disc.load_state_dict(state)
            disc.eval()
            return disc
        except Exception as e:
            logger.warning(f"discriminator unavailable: {e}")
            return None

    def _score_proposals(self, variations) -> Dict[str, Any]:
        """Verify step of propose–verify–refine: score every proposal with the
        discriminator. >= threshold → accepted; below → refine with structured
        feedback (never a silent rejection). Fail-open when unavailable."""
        out: Dict[str, Any] = {"available": self._discriminator is not None,
                               "scores": [], "threshold": self._discriminator_threshold,
                               "accepted": [], "refine": []}
        if self._discriminator is None or not variations:
            return out
        try:
            import torch as _torch
            from reasoning_engine.adversarial.discriminator import (
                HypergraphContextExtractor,
            )
            hg = getattr(getattr(self.learner, "neuro_store", None),
                         "hypergraph", None)
            extractor = HypergraphContextExtractor(hg) if hg is not None else None
            with _torch.no_grad():
                for i, var in enumerate(variations):
                    try:
                        v = var if _torch.is_tensor(var) else _torch.as_tensor(var)
                        vec = v.reshape(-1, v.shape[-1]).mean(dim=0).flatten()
                        if vec.numel() > 128:
                            vec = vec[:128]
                        elif vec.numel() < 128:
                            vec = _torch.nn.functional.pad(vec, (0, 128 - vec.numel()))
                        if extractor is not None:
                            ctx = extractor.features_for("proposal")
                        else:
                            ctx = _torch.zeros(8)
                        score = float(self._discriminator.score(
                            vec.unsqueeze(0), ctx.unsqueeze(0)).item())
                    except Exception as e:
                        logger.warning(f"discriminator scoring failed on proposal {i}: {e}")
                        score = None
                    out["scores"].append(score)
                    if score is None:
                        continue
                    verdict = "accepted" if score >= self._discriminator_threshold else "refine"
                    self.discriminator_trace.append({
                        "proposal": i, "score": round(score, 4), "verdict": verdict})
                    if verdict == "accepted":
                        out["accepted"].append(i)
                    else:
                        out["refine"].append({
                            "index": i, "score": round(score, 4),
                            "feedback": {
                                "reason": "low_realism_score",
                                "score": round(score, 4),
                                "suggestion": ("re-propose with stronger grounding "
                                               "in hypergraph context; the "
                                               "discriminator judged this "
                                               "candidate ungrounded"),
                            }})
        except Exception as e:
            logger.warning(f"discriminator scoring pass failed: {e}")
        return out

    def _init_governance_hooks(self):
        """Load governance modules if available; never raise on failure."""
        try:
            from governance.adversarial_detection import AdversarialDetector
            self._governance_hooks['adversarial'] = AdversarialDetector()
        except Exception as e:
            logger.warning(f"governance hook adversarial unavailable: {e}")
        try:
            from governance.trust_score_system import TrustScoreSystem
            ts = TrustScoreSystem()
            # Register the orchestrator as a tracked source (audit fix,
            # deleg_2d84fcf0 concern 2: unregistered source made the trust
            # hook permanent dead weight returning status=unknown).
            try:
                ts.register_source('orchestrator')
            except Exception as e:
                logger.warning(f"governance trust source registration failed: {e}")
            self._governance_hooks['trust'] = ts
        except Exception as e:
            logger.warning(f"governance hook trust unavailable: {e}")
        try:
            from governance.fail_safe import FailSafeSystem
            self._governance_hooks['fail_safe'] = FailSafeSystem()
        except Exception as e:
            logger.warning(f"governance hook fail_safe unavailable: {e}")
        try:
            from governance.meta_cognition import MetaCognition
            self._governance_hooks['meta_cognition'] = MetaCognition()
        except Exception as e:
            logger.warning(f"governance hook meta_cognition unavailable: {e}")

    def _gov_event(self, hook: str, **data):
        """Record a governance hook event (observability for tests + audit)."""
        event = {'hook': hook, 'ts': datetime.now().isoformat(), **data}
        self.governance_events.append(event)
        return event

    def _run_governance_preflight(self, task_description: str, params: Dict[str, Any],
                                  task_type: str) -> Dict[str, Any]:
        """Hooks (a)+(b): adversarial/trust preflight + fail_safe irreversible gate.

        Fail-open: any governance exception is logged and recorded as an error
        event; the task proceeds regardless. Returns governance metadata dict.

        Strict-screening exception (audit 2026-12-16, teeth test): under
        DIANA_FAILSAFE_STRICT (default on) a MISSING adversarial or trust
        hook aborts the task instead of silently downgrading the safety
        envelope — screening fires on every task, so an absent screener is
        an ungated run, not a degraded one. DIANA_FAILSAFE_STRICT=0 (local
        experiments only) restores pure fail-open with loud events.
        """
        gov: Dict[str, Any] = {'hooks_fired': 0, 'events': []}

        # (a) adversarial input check + trust report
        adv = self._governance_hooks.get('adversarial')
        if adv is not None:
            try:
                verdict = adv.analyze_input(str(task_description), context={'task_type': task_type})
                gov['hooks_fired'] += 1
                self._gov_event('adversarial_preflight', verdict=verdict)
                gov['events'].append({'hook': 'adversarial_preflight', 'verdict': verdict})
            except Exception as e:
                self._gov_event('adversarial_preflight', error=str(e))
                gov['events'].append({'hook': 'adversarial_preflight', 'error': str(e)})

        trust = self._governance_hooks.get('trust')
        if trust is not None:
            try:
                report = trust.get_trust_report('orchestrator')
                gov['hooks_fired'] += 1
                self._gov_event('trust_check', report=report)
                gov['events'].append({'hook': 'trust_check', 'report': report})
            except Exception as e:
                self._gov_event('trust_check', error=str(e))
                gov['events'].append({'hook': 'trust_check', 'error': str(e)})

        # (a2) strict screening gate — same DIANA_FAILSAFE_STRICT contract as
        # the irreversible fail_safe gate below; missing screening hooks abort
        # under strict (default) and only log loudly when relaxed.
        strict = os.environ.get('DIANA_FAILSAFE_STRICT', '1') != '0'
        for hook_name, reason in (('adversarial', 'adversarial_module_unavailable'),
                                  ('trust', 'trust_module_unavailable')):
            if self._governance_hooks.get(hook_name) is None:
                self._gov_event(hook_name + '_gate', error=reason)
                gov['events'].append({'hook': hook_name + '_gate', 'error': reason})
                if strict:
                    gov['abort'] = True
                    gov['abort_reason'] = reason
                    return gov

        # (b) fail_safe gate — ONLY for actions marked irreversible.
        # Doctrine: the meatsack gates the irreversible; the hypergraph gates
        # everything else. ENFORCEMENT (audit fix, deleg_2d84fcf0 concern 1):
        # a BLOCK or EMERGENCY_STOP verdict ABORTS the task before execution;
        # REQUIRE_APPROVAL/ESCALATE surface requires_approval in the governance
        # metadata and proceed pending approval. If the gate itself errors, the
        # task proceeds but the error is loudly recorded (fail-open on the
        # harness, fail-closed inside FailSafeSystem itself, which BLOCKs on
        # its own internal evaluation failure).
        if params.get('irreversible'):
            fs = self._governance_hooks.get('fail_safe')
            if fs is not None:
                try:
                    verdict = fs.evaluate_safety(str(task_description),
                                                 context={'task_type': task_type,
                                                          'irreversible': True,
                                                          'action_type': params.get('action_type'),
                                                          'parameters': params,
                                                          'priority': params.get('priority')})
                    gov['hooks_fired'] += 1
                    decision = verdict.get('safety_decision')
                    decision_val = getattr(decision, 'value', decision)
                    gov['requires_approval'] = bool(verdict.get('requires_approval'))
                    gov['safety_decision'] = decision_val
                    blocked = decision_val in ('block', 'emergency_stop') or verdict.get('emergency_stop')
                    if blocked:
                        gov['abort'] = True
                    self._gov_event('fail_safe_gate', verdict=verdict, blocked=blocked)
                    gov['events'].append({'hook': 'fail_safe_gate', 'verdict': verdict,
                                          'blocked': blocked})
                except Exception as e:
                    self._gov_event('fail_safe_gate', error=str(e))
                    gov['events'].append({'hook': 'fail_safe_gate', 'error': str(e)})
            else:
                # ENFORCEMENT (fail-open closure): an IRREVERSIBLE action with
                # no fail_safe gate present must not proceed on a silent log
                # entry — the gate is the thing that gates the irreversible.
                # A missing/failed gate therefore aborts the task with a
                # distinct, loud reason instead of executing ungated.
                # DIANA_FAILSAFE_STRICT=0 relaxes this to the old fail-open
                # behavior (loud warning, task proceeds) for local
                # experiments only; default is strict.
                strict = os.environ.get('DIANA_FAILSAFE_STRICT', '1') != '0'
                self._gov_event('fail_safe_gate', error='fail_safe module unavailable')
                gov['events'].append({'hook': 'fail_safe_gate',
                                      'error': 'fail_safe module unavailable'})
                if strict:
                    gov['abort'] = True
                    gov['abort_reason'] = 'fail_safe_module_unavailable'

        return gov

    def _run_governance_posttask(self, task_description: str, task_type: str,
                                 success: bool, quality: float) -> None:
        """Hook (c): post-outcome meta-cognition reflection (fail-open)."""
        mc = self._governance_hooks.get('meta_cognition')
        if mc is not None:
            try:
                report = mc.self_assess()
                self._gov_event('meta_cognition_reflect',
                                task_type=task_type, success=success,
                                quality=quality, report=report)
            except Exception as e:
                self._gov_event('meta_cognition_reflect', error=str(e))

    def process_task(self, task_description: str, input_data: Any,
                    task_type: str = 'classification',
                    uncertainty_level: float = 0.5,
                    complexity: float = 0.5,
                    requires_exploration: bool = False,
                    has_prior_knowledge: bool = False,
                    time_sensitive: bool = False,
                    params: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Main entry point - process a task through the cognitive pipeline.

        1. Classify the task profile
        2. Select the best reasoning engine
        3. Adapt based on historical performance
        4. Execute via integration system
        5. Learn from outcome and store in memory
        """
        if params is None:
            params = {}

        self.tasks_processed += 1

        # Step 1: Build task profile
        profile = TaskProfile(
            task_type=task_type,
            uncertainty_level=uncertainty_level,
            complexity=complexity,
            requires_exploration=requires_exploration,
            has_prior_knowledge=has_prior_knowledge,
            time_sensitive=time_sensitive
        )

        # Step 2: Classify and select engine
        selection = self.classifier.classify(profile)

        # Step 3: Adapt based on learning history (neural + symbolic)
        adapted_selection = self.learner.adapt_selection(selection, task_type,
                                                        task_description=task_description)
        self.last_selection = adapted_selection

        # Merge any param overrides from adaptation
        final_params = {**params, **adapted_selection.params_override}

        # Map high-level task type to engine-specific sub-task names
        sub_task = self._resolve_subtask(
            adapted_selection.primary_engine, task_type, params=final_params
        )

        # Governance preflight: hooks (a) adversarial/trust + (b) fail_safe gate
        governance_meta = self._run_governance_preflight(task_description, final_params, task_type)

        # Enforced fail_safe gate: BLOCK / EMERGENCY_STOP aborts BEFORE execution
        if governance_meta.get('abort'):
            self._gov_event('fail_safe_abort', task_description=task_description,
                            reason=governance_meta.get('abort_reason', 'blocked'))
            reason = governance_meta.get('abort_reason', 'fail_safe_blocked')
            message = ('Action blocked: fail_safe module unavailable for an '
                       'irreversible action (ungated execution is not allowed).'
                       if reason == 'fail_safe_module_unavailable' else
                       'Action blocked by fail_safe gate (irreversible action).')
            return {
                'success': False,
                'error': 'governance_blocked',
                'governance': governance_meta,
                'message': message,
            }

        # Step 4: Execute via integration system
        result = self.integration.execute_reasoning_task(
            module=adapted_selection.primary_engine,
            task=sub_task,
            input_data=input_data,
            params=final_params
        )

        # Step 5: Learn from outcome (stores in hypergraph + xLSTM)
        success = result.get('success', False)
        quality = self._estimate_quality(result, adapted_selection.primary_engine)
        self.learner.record_outcome(
            engine_used=adapted_selection.primary_engine,
            task_type=task_type,
            success=success,
            quality_score=quality,
            task_description=task_description
        )

        # Governance post-task: hook (c) meta-cognition reflection
        self._run_governance_posttask(task_description, task_type, success, quality)

        # Enrich result with orchestration metadata
        if success:
            result['orchestration'] = {
                'session_id': self.session_id,
                'engine_selected': adapted_selection.primary_engine,
                'selection_confidence': adapted_selection.confidence,
                'adaptation_applied': selection.primary_engine != adapted_selection.primary_engine,
                'quality_estimate': quality,
                'tasks_in_session': self.tasks_processed
            }
        result['governance'] = governance_meta

        return result

    def _resolve_subtask(self, engine: str, task_type: str, params: Dict[str, Any] = None) -> str:
        """
        Map high-level task type to engine-specific sub-task names.
        
        The integration module expects specific sub-task identifiers per engine.
        E.g., Monte Carlo needs 'pi', 'normal', 'var', or 'integration' — not 'estimation'.
        """
        if params is None:
            params = {}

        # Monte Carlo has the most specific sub-tasks
        if engine == 'monte_carlo':
            mc_subtask = params.get('mc_task')
            if mc_subtask in ('pi', 'normal', 'var', 'integration'):
                return mc_subtask
            # Default mapping by task type
            mc_defaults = {
                'estimation': 'pi',
                'prediction': 'normal',
                'decision': 'var',
            }
            return mc_defaults.get(task_type, 'pi')

        # Bayesian: uses 'inference' for classification/prediction/decision
        if engine == 'bayesian':
            return 'inference'

        # Genetic: uses 'optimization' or 'evolution'
        if engine == 'genetic':
            return 'optimization'

        # Fuzzy: uses 'evaluation'
        if engine == 'fuzzy':
            return 'evaluation'

        # Default: pass through the task type as-is
        return task_type

    # staticmethod: shared with diana_v3_adapter (CIS wiring 2026-11-25) so
    # recorded outcome quality comes from ONE source of truth, not a copy.
    @staticmethod
    def _estimate_quality(result: Dict[str, Any], engine: str) -> float:
        """Estimate the quality of a reasoning result (0-1)"""
        if not result.get('success'):
            return 0.0

        res = result.get('result')
        if res is None:
            return 0.5  # succeeded but no structured result

        # Handle SimulationResult objects (monte_carlo returns these directly)
        if hasattr(res, 'statistics'):
            ci = getattr(res, 'confidence_intervals', {}) or {}
            if isinstance(ci, dict) and '95%' in ci:
                interval = ci['95%']
                if isinstance(interval, (list, tuple)) and len(interval) == 2:
                    width = abs(interval[1] - interval[0])
                    return max(1.0 - min(width / 10.0, 1.0), 0.1)
            return 0.5  # statistics present but no CI: quality unknown, neutral

        # Engine-specific quality heuristics for dict results
        # Generic first: any result carrying an explicit self-reported
        # quality key is credited regardless of which engine produced it
        # (mixed shapes were previously scored by the fixed 0.7 default).
        if isinstance(res, dict):
            for key in ('confidence', 'certainty', 'certainty_score'):
                v = res.get(key)
                if isinstance(v, (int, float)) and 0.0 <= v <= 1.0:
                    return float(v)
            fitness = res.get('best_fitness')
            if isinstance(fitness, (int, float)) and fitness > 0:
                return min(float(fitness), 1.0)

        if engine == 'bayesian':
            confidence = res.get('confidence', 0.5)
            if isinstance(confidence, (int, float)) and 0.0 <= confidence <= 1.0:
                return float(confidence)

        elif engine == 'genetic':
            fitness = res.get('best_fitness', 0)
            # Normalize - higher fitness is better, cap at reasonable range
            return min(float(fitness), 1.0) if fitness > 0 else 0.5

        elif engine == 'fuzzy':
            certainty = res.get('certainty_score', res.get('certainty', 0.5))
            if isinstance(certainty, (int, float)) and 0.0 <= certainty <= 1.0:
                return float(certainty)

        elif engine == 'monte_carlo':
            ci = res.get('confidence_intervals', {})
            # Narrower CI relative to mean = higher quality
            if ci and '95%' in ci:
                interval = ci['95%']
                if isinstance(interval, (list, tuple)) and len(interval) == 2:
                    width = abs(interval[1] - interval[0])
                    return max(1.0 - min(width / 10.0, 1.0), 0.1)

        # No quality-bearing field at all: NEUTRAL prior, not optimistic.
        # The old fixed 0.7 inflated the reliability mean whenever a result
        # came back in an unexpected shape — the learning signal read noise
        # as "pretty good". 0.5 means "succeeded, quality unknown".
        return 0.5

    def get_cognitive_state(self) -> Dict[str, Any]:
        """Get the current state of the cognitive system"""
        base_status = self.integration.get_system_status()
        base_status['orchestration'] = {
            'session_id': self.session_id,
            'tasks_processed': self.tasks_processed,
            'engine_reliability': {
                engine: self.learner.get_engine_reliability(engine)
                for engine in ['bayesian', 'genetic', 'fuzzy', 'monte_carlo']
            },
            'last_selection': str(self.last_selection) if self.last_selection else None,
            'task_outcomes_count': len(self.learner.task_outcomes)
        }
        return base_status

    def reflect_on_session(self) -> Dict[str, Any]:
        """Reflect on what happened in this session - meta-cognition"""
        outcomes = self.learner.task_outcomes
        if not outcomes:
            return {'reflection': 'No tasks processed yet'}

        # Analyze patterns
        engine_usage = {}
        success_by_engine = {}
        for outcome in outcomes:
            eng = outcome['engine']
            engine_usage[eng] = engine_usage.get(eng, 0) + 1
            if eng not in success_by_engine:
                success_by_engine[eng] = []
            success_by_engine[eng].append(outcome['success'])

        # Find most reliable engine for this session
        reliability = {}
        for eng, successes in success_by_engine.items():
            reliability[eng] = sum(successes) / len(successes) if successes else 0

        best_engine = max(reliability, key=reliability.get) if reliability else 'none'

        return {
            'session_id': self.session_id,
            'tasks_processed': self.tasks_processed,
            'engine_usage_counts': engine_usage,
            'reliability_by_engine': reliability,
            'most_reliable_engine': best_engine,
            'overall_success_rate': sum(1 for o in outcomes if o['success']) / len(outcomes),
            'reflection_timestamp': datetime.now().isoformat()
        }

    def save_checkpoint(self, name: str = None) -> str:
        """Save checkpoint including orchestration state"""
        checkpoint_path = self.integration.save_checkpoint(name)

        # Also save orchestration metadata
        meta = {
            'session_id': self.session_id,
            'tasks_processed': self.tasks_processed,
            'learning_history': self.learner.success_history.copy(),
            'task_outcomes': self.learner.task_outcomes[-50:],  # last 50
            'timestamp': datetime.now().isoformat()
        }

        meta_path = checkpoint_path.replace('.pkl', '_orchestration.json')
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)

        return checkpoint_path

    # ========================================================================
    # CREATIVITY & CONSCIOUSNESS — Real cognitive capabilities
    # ========================================================================

    def evaluate_consciousness(self) -> Dict[str, Any]:
        """Run the full consciousness evaluation battery.

        Uses real xLSTM forward passes to measure:
        - Pattern discrimination (awareness)
        - Creative capacity (neural tickling + novelty/coherence)
        - Self-reflection consistency (meta-cognition)

        Results are stored and returned. Not hardcoded — each score is
        computed from actual model computation.
        """
        if self.consciousness is None:
            return {'error': 'Consciousness tests not available'}

        report = self.consciousness.run_full_battery(
            creativity_engine=self.creativity_engine
        )
        self.last_consciousness_report = report

        # Store the consciousness state in neuro-symbolic memory
        self.integration.store_state(
            module='consciousness',
            operation='evaluation',
            input_data={'consciousness_state': self.consciousness.consciousness_state},
            output_data=report,
            metadata={'session_id': self.session_id}
        )

        return report

    def generate_creative_variations(self, seed_content: Any = None,
                                     iterations: int = 5) -> Dict[str, Any]:
        """Generate creative variations from a seed using neural tickling.

        Takes a seed (or generates one from content), applies Thaler's
        neural tickling through the xLSTM, and returns the variations
        with their creativity scores.
        """
        if self.creativity_engine is None:
            return {'error': 'Creativity engine not available'}

        # Generate seed from content or random
        if seed_content is not None:
            seed = self.integration._content_to_tensor(seed_content).unsqueeze(0)
        else:
            ed = self.integration.embedding_dim
            seed = torch.randn(1, 32, ed)

        variations = self.creativity_engine.creative_generation(seed, iterations=iterations)
        scores = self.creativity_engine.evaluate_creativity(variations)

        # Task 4.2: verify step — discriminator scores every proposal
        discriminator = self._score_proposals(variations)

        return {
            'num_variations': len(variations),
            'creativity_scores': scores,
            'avg_creativity': float(np.mean(scores)) if scores else 0.0,
            'max_creativity': float(np.max(scores)) if scores else 0.0,
            'seed_shape': list(seed.shape),
            'discriminator': discriminator
        }

    # ========================================================================
    # SLEEP / DREAM CYCLE — Memory consolidation and creative recombination
    # ========================================================================

    def sleep_cycle(self, duration: int = 10) -> Dict[str, Any]:
        """Run a sleep/dream cycle for memory consolidation.

        During sleep, the system:
        1. REPLAY: Re-encodes all stored neural memories through xLSTM,
           strengthening the most-accessed ones and letting weak ones fade
        2. DREAM: Uses the creativity engine to generate novel combinations
           of existing memories — "dreaming" about related concepts
        3. CONSOLIDATE: Stores the dream-generated insights back into
           neuro-symbolic memory as new connections

        This is inspired by biological sleep cycles where the hippocampus
        replays experiences and the cortex consolidates them into long-term
        memory, with REM sleep producing creative associations.

        Args:
            duration: Number of dream iterations (default 10)

        Returns:
            Summary of the sleep cycle activity.
        """
        import time as _time

        cycle_start = _time.time()
        results = {
            'phase': 'sleep',
            'start_time': datetime.now().isoformat(),
            'memories_replayed': 0,
            'dreams_generated': 0,
            'insights_stored': 0,
            'creativity_scores': []
        }

        # --- Phase 1: REPLAY — re-encode existing memories ---
        neural_store = self.integration._neural_store
        if neural_store:
            memories = list(neural_store.items())
            for key, embedding in memories:
                # Re-process the embedding through xLSTM to strengthen it
                try:
                    with torch.no_grad():
                        # Use the embedding as input — xLSTM processes it
                        # and produces a refined version
                        refined = self.integration.memory_system(
                            embedding.unsqueeze(0).unsqueeze(0)
                        )
                    # Update the neural store with the refined embedding
                    neural_store[key] = refined.squeeze(0).squeeze(0)
                    results['memories_replayed'] += 1
                except Exception:
                    pass  # Skip memories that can't be replayed

        # --- Phase 2: DREAM — creative recombination ---
        if self.creativity_engine is not None and neural_store:
            # Pick random pairs of memories and "dream" about their combinations
            import random
            memory_keys = list(neural_store.keys())
            dream_count = 0

            for _ in range(duration):
                if len(memory_keys) < 2:
                    break

                # Pick two random memories to combine
                k1, k2 = random.sample(memory_keys, 2)
                e1 = neural_store[k1]
                e2 = neural_store[k2]

                # Blend the two memories — this is the "dream seed"
                blend_weight = random.uniform(0.3, 0.7)
                dream_seed = (blend_weight * e1 + (1 - blend_weight) * e2)

                # Apply neural tickling to the blend — generate creative variations
                variations = self.creativity_engine.creative_generation(
                    dream_seed.unsqueeze(0).unsqueeze(0),
                    iterations=2
                )

                # Evaluate the creativity of the dream
                scores = self.creativity_engine.evaluate_creativity(variations)
                if scores:
                    results['creativity_scores'].extend(scores)
                    dream_count += 1

                    # If a dream is creative enough, store it as an insight
                    max_score = max(scores)
                    if max_score > 0.3:  # threshold for memorable dreams
                        # Store the dream as a new cognitive state
                        self.integration.store_state(
                            module='dream',
                            operation='recombination',
                            input_data={
                                'source_memories': [k1, k2],
                                'blend_weight': blend_weight
                            },
                            output_data={
                                'creativity_score': max_score,
                                'dream_type': 'associative'
                            },
                            metadata={
                                'phase': 'sleep',
                                'cycle': self.session_id,
                                'is_dream': True
                            }
                        )
                        results['insights_stored'] += 1

            results['dreams_generated'] = dream_count

        # --- Phase 3: CONSOLIDATE — update consciousness state ---
        if self.consciousness is not None:
            # Run a light consciousness check after sleep
            try:
                # Just test self-reflection — it's the most relevant post-sleep
                reflection = self.consciousness.test_self_reflection()
                results['post_sleep_reflection'] = reflection
            except Exception:
                pass

        results['end_time'] = datetime.now().isoformat()
        results['duration_seconds'] = _time.time() - cycle_start

        if results['creativity_scores']:
            results['avg_dream_creativity'] = float(np.mean(results['creativity_scores']))
            results['max_dream_creativity'] = float(np.max(results['creativity_scores']))

        return results
