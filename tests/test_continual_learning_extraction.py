"""Extraction boundary tests (FoxCore audit 2026-12-16, step 1).

orchestrator.py was a 1,155-line monolith. LearningAccumulator (the CIS
continual-learning engine) now lives in continual_learning.py, and the
routing DTOs (TaskProfile, EngineSelection) live in selection.py.
orchestrator.py re-exports all three names for backward compatibility —
these tests pin both the new homes and the compat surface, so a future
'cleanup' can't silently re-inline the modules or break the re-exports.
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'cognitive_architecture'))


def test_learning_accumulator_lives_in_continual_learning():
    import continual_learning
    from continual_learning import LearningAccumulator
    acc = LearningAccumulator(use_neuro_symbolic=False)
    acc.record_outcome('fuzzy', 'estimation', True, 0.8, 'test task')
    assert acc.get_engine_reliability('fuzzy') > 0  # below min-samples it uses the prior


def test_dtos_live_in_selection():
    from selection import TaskProfile, EngineSelection
    sel = EngineSelection(primary_engine='bayesian', rationale='r', confidence=0.9)
    assert sel.fallback_engines == []
    assert TaskProfile(task_type='estimation').complexity == 0.5


def test_orchestrator_reexports_remain_importable():
    # backward-compat surface: existing imports keep working
    from orchestrator import (  # noqa: F401
        LearningAccumulator, TaskProfile, EngineSelection, CognitiveOrchestrator,
    )


def test_adapt_selection_still_routes_through_learner():
    """The orchestrator's dispatch path must still reach the extracted
    learner — a broken re-export or import would surface here as the
    task succeeding WITHOUT any adaptation having been consulted."""
    from orchestrator import CognitiveOrchestrator, EngineSelection
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        orch = CognitiveOrchestrator(memory_dir=td, checkpoint_dir=td)
        # A faltering primary with a healthier fallback must be adapted away
        for _ in range(10):
            orch.learner.record_outcome('bayesian', 'estimation', False, 0.0, 'bad run')
            orch.learner.record_outcome('fuzzy', 'estimation', True, 0.9, 'good run')
        sel = EngineSelection(primary_engine='bayesian', rationale='r',
                              confidence=0.9, fallback_engines=['fuzzy'])
        adapted = orch.learner.adapt_selection(sel, 'estimation', 'estimate pi')
        assert adapted.primary_engine == 'fuzzy'


def test_unknown_engine_does_not_crash_record_outcome():
    """Gemini's blind find (2026-12-16), verified live before the fix:
    record_outcome('xgboost', ...) raised KeyError because success_history
    only pre-seeds the four built-in engines while success_history_by_type
    used setdefault. An orchestrator that routes to a fifth engine must not
    crash its own memory organ for the privilege."""
    from continual_learning import LearningAccumulator
    acc = LearningAccumulator(use_neuro_symbolic=False)
    acc.record_outcome('xgboost', 'estimation', True, 0.9, 't1')  # was: KeyError
    assert acc.get_engine_reliability('xgboost') == 0.5  # prior until 5 samples
    acc.record_outcome('fuzzy', 'estimation', True, 0.8, 't2')
    assert 'fuzzy' in acc.success_history


def test_metacognition_tail_lives_in_mixin():
    """Extraction step 2: the reflection/dream/creativity subsystem lives in
    metacognition.py as MetacognitionMixin; orchestrator inherits it and the
    public methods still resolve. save_checkpoint and _load_discriminator
    deliberately stayed in the router (state/init concerns)."""
    import metacognition
    from orchestrator import CognitiveOrchestrator
    for name in ('reflect_on_session', 'evaluate_consciousness',
                 'generate_creative_variations', 'sleep_cycle', '_score_proposals'):
        assert hasattr(metacognition.MetacognitionMixin, name), name
        assert hasattr(CognitiveOrchestrator, name), name
    assert not hasattr(metacognition.MetacognitionMixin, 'save_checkpoint')
    assert hasattr(CognitiveOrchestrator, 'save_checkpoint')
    import inspect
    src = inspect.getsource(metacognition.MetacognitionMixin.reflect_on_session)
    assert 'def reflect_on_session' in src


def test_reflection_and_dream_run_through_mixin(tmp_path=None):
    """Live smoke: the extracted tail actually executes through the mixin."""
    import tempfile
    from orchestrator import CognitiveOrchestrator
    with tempfile.TemporaryDirectory() as td:
        orch = CognitiveOrchestrator(memory_dir=td, checkpoint_dir=td)
        report = orch.reflect_on_session()
        assert isinstance(report, dict) and 'reflection' in report
        r = orch.sleep_cycle(duration=0)
        assert isinstance(r, dict) and 'duration_seconds' in r
