"""
Cognitive Orchestrator - The brain of Diana v3
Decides which reasoning engine to use, routes tasks, and feeds learnings back through xLSTM memory.
"""

import sys
import os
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
from selection import TaskProfile, EngineSelection  # shared DTOs (extracted 2026-12-16)
from continual_learning import LearningAccumulator  # CIS learner (extracted 2026-12-16)
from metacognition import MetacognitionMixin  # reflection/dream/creativity tail (extracted 2026-12-16)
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
        # Confidence 2026-12-15 (learning-dynamics F1): the previous formula
        # max(top, 0.5)/max(top, 0.1) was a CONSTANT 1.0 — top IS max(score).
        # That made the CIS neural gate's margin (mu_c - confidence >= 0.15)
        # mathematically unreachable (needs mu_c >= 1.15), so the
        # neuro-symbolic path could never fire (0 fires in 300 probe rounds).
        # Real confidence = how far the winner leads the runner-up:
        # a tie scores 0.5, total dominance approaches 1.0.
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        gap_frac = (ranked[0][1] - second) / max(ranked[0][1], 0.1)
        confidence = 0.5 + 0.5 * gap_frac

        # Task-type honesty floor (kit's stranger deep-dive 2026-12-31):
        # when NO engine lists this task_type as a strength, the selection
        # is an untrained guess driven only by generic bonuses — it must
        # never present itself as confident. Cap at 0.5 and say so.
        any_strength_match = any(
            task_profile.task_type in caps['strengths']
            for caps in self.ENGINE_CAPABILITIES.values())
        if not any_strength_match:
            confidence = min(confidence, 0.5)
            rationale = (
                f"No engine lists task_type '{task_profile.task_type}' as a "
                f"strength — untrained router guess, score {confidence:.2f}")
        else:
            rationale = f"Scored {confidence:.2f} for {task_profile.task_type}"

        return EngineSelection(
            primary_engine=primary,
            rationale=rationale,
            confidence=min(confidence, 1.0),
            fallback_engines=[e[0] for e in ranked[1:]]
        )


class CognitiveOrchestrator(MetacognitionMixin):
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

        # Map high-level task type to engine-specific sub-task names.
        # None = no honest engine path for this task type — refuse instead
        # of running an unrelated canned demo with inflated quality.
        sub_task = self._resolve_subtask(
            adapted_selection.primary_engine, task_type, params=final_params
        )
        if sub_task is None:
            return {
                'success': False,
                'error': 'no_engine_path',
                'message': (
                    f"No engine path is trained for task_type '{task_type}' "
                    f"on engine '{adapted_selection.primary_engine}'. "
                    "Pass explicit params (e.g. mc_task) for a supported "
                    "subtask, or extend _resolve_subtask with a mapping. "
                    "Refusing to answer with an unrelated canned result."),
                'orchestration': {'engine_selected': adapted_selection.primary_engine},
            }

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
            # Default mapping by task type. NO silent 'pi' fallback (kit's
            # stranger deep-dive 2026-12-31): the old get(task_type, 'pi')
            # sent every unmapped task — 'response', small talk, anything —
            # to a canned pi estimation presented with 0.99 quality. An
            # unmapped task type is an honest refusal, not a demo.
            mc_defaults = {
                'estimation': 'pi',
                'prediction': 'normal',
                'decision': 'var',
            }
            if task_type not in mc_defaults:
                return None  # caller refuses honestly (see process_task)
            return mc_defaults[task_type]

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

    def save_checkpoint(self, name: str = None) -> str:
        """Save checkpoint including orchestration state"""
        checkpoint_path = self.integration.save_checkpoint(name)

        # Also save orchestration metadata
        # 2026-12-15 (dream audit C): the learner's learned judgment must
        # survive the checkpoint. Adds the exact Beta posteriors and the
        # per-type success history (both were previously unwritten — the
        # file was a write-only diary), and the FULL outcome list (was [-50:]).
        meta = {
            'session_id': self.session_id,
            'tasks_processed': self.tasks_processed,
            'learning_history': self.learner.success_history.copy(),
            'success_history_by_type': {
                eng: {t: list(v) for t, v in tv.items()}
                for eng, tv in self.learner.success_history_by_type.items()},
            'posterior': {f"{eng}|{ttype}": [float(ab[0]), float(ab[1])]
                          for (eng, ttype), ab in self.learner._posterior.items()},
            'task_outcomes': self.learner.task_outcomes,
            'timestamp': datetime.now().isoformat()
        }

        meta_path = checkpoint_path.replace('.pkl', '_orchestration.json')
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)

        return checkpoint_path

    def load_checkpoint(self, path: str) -> bool:
        """Restore full orchestration state (identity continuity).

        Dream audit 2026-12-15: integration.load_checkpoint restored the
        memory organs, but the learner woke amnesiac — posteriors reset to
        prior, and _orchestration.json (learning_history, task_outcomes) was
        a write-only diary nothing ever read back. This is that read.

        Continuity precedence: exact saved posteriors (bit-identical) >
        migration seeded from per-type outcome history (approximate — no
        evidence decay in the migration) > priors (pre-continuity files).
        """
        if not self.integration.load_checkpoint(path):
            return False
        meta_path = path.replace('.pkl', '_orchestration.json')
        if not os.path.exists(meta_path):
            # Memory restored; learner has nothing to restore from.
            return True
        with open(meta_path, 'r') as f:
            meta = json.load(f)

        learner = self.learner
        outcomes = list(meta.get('task_outcomes', []))
        learner.task_outcomes = outcomes
        max_seq = 0
        for o in outcomes:
            flat = o.get('quality', 0.0) if o.get('success') else 0.0
            if not (flat > 0):
                flat = 0.0
            learner.success_history.setdefault(o['engine'], []).append(flat)
            learner.success_history_by_type.setdefault(o['engine'], {})\
                                           .setdefault(o['task_type'], [])\
                                           .append(flat)
            oid = str(o.get('outcome_id', ''))
            if oid.startswith('outcome_') and oid.rsplit('_', 1)[-1].isdigit():
                max_seq = max(max_seq, int(oid.rsplit('_', 1)[-1]))
        learner._outcome_counter = max_seq + 1

        # Migration first (fills from history), then exact posteriors overlay.
        learner._seed_posteriors_from_history()
        for key_str, ab in (meta.get('posterior') or {}).items():
            eng, _, ttype = key_str.partition('|')
            learner._posterior[(eng, ttype)] = [float(ab[0]), float(ab[1])]
        # Explicit per-type history (saved since this fix) beats reconstruction.
        for eng, tv in (meta.get('success_history_by_type') or {}).items():
            for t, vals in tv.items():
                learner.success_history_by_type.setdefault(eng, {})[t] = list(vals)

        self.tasks_processed = meta.get('tasks_processed', self.tasks_processed)
        self.session_id = meta.get('session_id', self.session_id)
        return True

    # ========================================================================
    # CREATIVITY & CONSCIOUSNESS — Real cognitive capabilities
    # ========================================================================

