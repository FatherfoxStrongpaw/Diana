"""TDD tests for Task 6: llm_interface — text in, structured intent out.

Rule-based v1 (no LLM in the loop). Unknown input must ask for clarification,
never guess.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from interface_layer.llm_interface import parse


class TestParse:

    def test_monte_carlo_pi(self):
        assert parse("estimate pi by monte carlo with 10000 samples") == {
            "engine": "monte_carlo", "action": "pi",
            "params": {"samples": 10000},
        }

    def test_monte_carlo_normal(self):
        assert parse("simulate a normal distribution with 5000 samples") == {
            "engine": "monte_carlo", "action": "normal",
            "params": {"samples": 5000},
        }

    def test_bayesian_inference(self):
        result = parse("run bayesian inference on data 1 1 0 1 with prior alpha 2 beta 3")
        assert result["engine"] == "bayesian"
        assert result["action"] == "inference"
        assert result["params"]["data"] == [1, 1, 0, 1]
        assert result["params"]["prior"] == {"alpha": 2, "beta": 3}

    def test_genetic_optimization(self):
        result = parse("optimize sphere with a genetic algorithm, individual size 8, 30 generations")
        assert result["engine"] == "genetic"
        assert result["action"] == "optimization"
        assert result["params"]["fitness"] == "sphere"
        assert result["params"]["individual_size"] == 8
        assert result["params"]["n_generations"] == 30

    def test_fuzzy_evaluation(self):
        result = parse("fuzzy evaluate temperature 25 and pressure 1.2")
        assert result["engine"] == "fuzzy"
        assert result["action"] == "evaluation"
        assert result["params"]["inputs"] == {"temperature": 25.0, "pressure": 1.2}

    def test_unknown_input_never_guesses(self):
        assert parse("what is the meaning of life") == {
            "engine": None, "clarify": True,
        }

    def test_empty_input_never_guesses(self):
        assert parse("") == {"engine": None, "clarify": True}

    def test_engine_word_without_action_never_guesses(self):
        # mentions an engine but no parsable action/params
        assert parse("bayesian something something") == {"engine": None, "clarify": True}
