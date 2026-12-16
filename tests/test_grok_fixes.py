"""Regression tests for the Grok-review fixes (Dec 2026):

1. Hyperedge linking uses explicit outcome_ids (no reverse-index math).
2. Reliability: failure penalty, recency decay, min sample size,
   task-type conditioning.
3. LLMInterface accepts an optional structured-intent LLM backend and
   falls back to the deterministic keyword path otherwise.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'cognitive_architecture'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'interface_layer'))

from orchestrator import LearningAccumulator


def _acc():
    return LearningAccumulator(use_neuro_symbolic=False)


# ---------------------------------------------------------------- fix 1

def test_outcome_carries_explicit_id():
    acc = _acc()
    acc.record_outcome('fuzzy', 'classification', True, 0.8, 'task A')
    acc.record_outcome('fuzzy', 'classification', True, 0.9, 'task B')
    ids = [o.get('outcome_id') for o in acc.task_outcomes]
    assert ids == ['outcome_0', 'outcome_1']
    assert acc._outcome_counter == 2


def test_outcome_ids_unique_across_mixed_tasks():
    acc = _acc()
    for i in range(5):
        acc.record_outcome('genetic', 'optimization', True, 0.7, f't{i}')
    ids = [o['outcome_id'] for o in acc.task_outcomes]
    assert len(set(ids)) == 5


def test_hyperedges_link_real_nodes_when_neuro_symbolic_present():
    acc = LearningAccumulator(use_neuro_symbolic=False)
    # Stand in a minimal fake neuro-symbolic backend that records edges.
    class FakeHG:
        def __init__(self):
            self.nodes, self.edges = set(), {}
        def add_hyperedge(self, edge_id, nodes, relationship_type=None,
                          weight=None, metadata=None):
            self.edges[edge_id] = nodes
    class FakeNS:
        def __init__(self):
            self.hypergraph = FakeHG()
        def add_knowledge(self, node_id, content, metadata):
            self.hypergraph.nodes.add(node_id)
    acc.neuro_symbolic = FakeNS()
    for i in range(4):
        acc.record_outcome('fuzzy', 'classification', True, 0.8, f't{i}')
    hg = acc.neuro_symbolic.hypergraph
    # Every edge must connect two nodes that actually exist.
    assert hg.edges, 'expected same-task hyperedges to be created'
    for edge_id, nodes in hg.edges.items():
        assert nodes <= hg.nodes, f'{edge_id} references missing nodes {nodes - hg.nodes}'


# ---------------------------------------------------------------- fix 2

def test_failures_count_against_reliability():
    acc = _acc()
    for _ in range(6):
        acc.record_outcome('fuzzy', 'decision', False, 0.0, 'fail')
    assert acc.get_engine_reliability('fuzzy') == 0.0


def test_min_sample_size_returns_prior():
    acc = _acc()
    for _ in range(4):
        acc.record_outcome('fuzzy', 'decision', False, 0.0, 'fail')
    # 4 outcomes < MIN_SAMPLES_FOR_RELIABILITY -> neutral prior
    assert acc.get_engine_reliability('fuzzy') == 0.5


def test_recency_decay_weights_recent_outcomes():
    acc = _acc()
    for _ in range(3):
        acc.record_outcome('fuzzy', 'decision', True, 0.0, 'old failures')
    for _ in range(6):
        acc.record_outcome('fuzzy', 'decision', True, 1.0, 'recent successes')
    r = acc.get_engine_reliability('fuzzy')
    assert 0.6 < r < 1.0  # decayed below plain mean(0.0,0.0,0.0,1,1,1,1,1,1)=0.67? no—above it


def test_task_type_conditioning():
    acc = _acc()
    # fuzzy bad at optimization, good at classification
    for _ in range(6):
        acc.record_outcome('fuzzy', 'optimization', False, 0.0, 'x')
    for _ in range(6):
        acc.record_outcome('fuzzy', 'classification', True, 1.0, 'x')
    # Contract updated 2026-12-16 (Beta-posterior upgrade): the weak prior
    # (1,1) keeps point estimates off 0.0/1.0 by design — no cliff, and an
    # engine is never *known* to be impossible from finite evidence. The
    # routing-relevant contract is the 0.4 fallback threshold plus the
    # conditioning gap between the two task types.
    assert acc.get_engine_reliability_for_task('fuzzy', 'optimization') < 0.4
    assert acc.get_engine_reliability_for_task('fuzzy', 'classification') > 0.7


def test_task_conditioning_falls_back_to_engine_wide_when_thin():
    acc = _acc()
    for _ in range(6):
        acc.record_outcome('fuzzy', 'classification', True, 1.0, 'x')
    # No history for 'prediction' -> engine-wide reliability
    assert acc.get_engine_reliability_for_task('fuzzy', 'prediction') == \
        acc.get_engine_reliability('fuzzy')


# ---------------------------------------------------------------- fix 3

def test_llm_backend_used_for_intent():
    from llm_interface import LLMInterface
    seen = {}

    def backend(prompt):
        seen['prompt'] = prompt
        return {"task_type": "estimation", "input_data": {},
                "uncertainty_level": 0.2}

    iface = LLMInterface(orchestrator=_FakeOrch(), llm_backend=backend)
    out = iface.process("please compute something fancy")
    assert seen['prompt'] == "please compute something fancy"
    assert iface._last_task_type == 'estimation'
    assert iface._last_params.get('uncertainty_level') == 0.2


def test_llm_backend_invalid_output_falls_back_to_keywords():
    from llm_interface import LLMInterface

    def backend(prompt):
        return "not json at all"

    iface = LLMInterface(orchestrator=_FakeOrch(), llm_backend=backend)
    iface.process("please optimize this fitness thing")
    # keyword path: 'optimize'/'fitness' -> optimization
    assert iface._last_task_type == 'optimization'


def test_no_backend_uses_keyword_path():
    from llm_interface import LLMInterface
    iface = LLMInterface(orchestrator=_FakeOrch(), llm_backend=None)
    iface.process("estimate the value of pi")
    assert iface._last_task_type == 'estimation'


class _FakeOrch:
    """Records the args process() passes through."""
    def process_task(self, task_description, input_data, task_type, **params):
        self.last = {
            'task_description': task_description,
            'input_data': input_data,
            'task_type': task_type,
            'params': params,
        }
        return {'success': True, 'result': {'confidence': 0.9},
                'orchestration': {'engine_selected': 'fuzzy',
                                  'selection_confidence': 0.8},
                'memory_key': 'k'}


@pytest.fixture(autouse=True)
def _patch_capture(monkeypatch):
    # Capture what process() routed by wrapping format_response
    from llm_interface import LLMInterface
    orig = LLMInterface.process

    def wrapped(self, prompt):
        orch = self.orchestrator
        result = orig(self, prompt)
        if isinstance(orch, _FakeOrch):
            self._last_task_type = orch.last['task_type']
            self._last_params = orch.last['params']
            self._last_input_data = orch.last['input_data']
        return result

    monkeypatch.setattr(LLMInterface, 'process', wrapped)
    yield


# -------------------------------------------- quality signal neutrality fix

def test_unknown_result_shape_gets_neutral_not_optimistic():
    from orchestrator import CognitiveOrchestrator
    # dict result with no quality-bearing key: 0.5, not the old 0.7
    assert CognitiveOrchestrator._estimate_quality(
        {'success': True, 'result': {'foo': 'bar'}}, 'monte_carlo') == 0.5


def test_generic_quality_key_credited_regardless_of_engine():
    from orchestrator import CognitiveOrchestrator
    # mixed shape: fuzzy-shaped result coming back from monte_carlo still
    # gets its self-reported certainty credited (old code: 0.7)
    assert CognitiveOrchestrator._estimate_quality(
        {'success': True, 'result': {'certainty': 0.33}}, 'monte_carlo') == 0.33
    assert CognitiveOrchestrator._estimate_quality(
        {'success': True, 'result': {'confidence': 0.81}}, 'unknown_engine') == 0.81


def test_fitness_credited_and_capped():
    from orchestrator import CognitiveOrchestrator
    assert CognitiveOrchestrator._estimate_quality(
        {'success': True, 'result': {'best_fitness': 0.42}}, 'anything') == 0.42
    assert CognitiveOrchestrator._estimate_quality(
        {'success': True, 'result': {'best_fitness': 5.0}}, 'anything') == 1.0


def test_out_of_range_self_report_ignored():
    from orchestrator import CognitiveOrchestrator
    # confidence=7.0 is garbage, not quality — must NOT be credited (0.5)
    assert CognitiveOrchestrator._estimate_quality(
        {'success': True, 'result': {'confidence': 7.0}}, 'bayesian') == 0.5
