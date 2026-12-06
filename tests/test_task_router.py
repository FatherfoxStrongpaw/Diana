"""TDD tests for Task 7: task_router — intent to engine, via cognitive_integration.

No engine code is modified (no-touch rule). Unknown engine raises RoutingError.
"""

import sys
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from interface_layer.llm_interface import parse
from interface_layer.task_router import route, RoutingError


class TestRoute:

    def test_monte_carlo_pi_returns_float_in_range(self):
        intent = parse("estimate pi by monte carlo with 10000 samples")
        result = route(intent)
        assert isinstance(result, float)
        assert 3.0 <= result <= 3.4

    def test_bayesian_returns_posterior_summary(self):
        intent = parse("run bayesian inference on data 1 1 0 1 1 with prior alpha 1 beta 1")
        result = route(intent)
        assert isinstance(result, dict)
        assert "result" in result or "posterior" in result or "confidence" in result

    def test_genetic_returns_optimization_result(self):
        intent = parse("optimize sphere with a genetic algorithm, individual size 6, 20 generations")
        result = route(intent)
        assert isinstance(result, dict)
        assert "best_fitness" in result or "fitness" in result or "result" in result

    def test_fuzzy_returns_decision(self):
        intent = parse("fuzzy evaluate temperature 25 and pressure 1.2")
        result = route(intent)
        assert isinstance(result, dict)
        assert "result" in result

    def test_unknown_engine_raises_routing_error(self):
        with pytest.raises(RoutingError):
            route({"engine": "warp_drive", "action": "engage", "params": {}})

    def test_clarify_intent_raises_routing_error(self):
        with pytest.raises(RoutingError):
            route({"engine": None, "clarify": True})
