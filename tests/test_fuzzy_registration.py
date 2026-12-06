"""Type-2 fuzzy variable registration (2026-11-25).

Root cause: Type2FuzzyLogicSystem.evaluate only fires a rule when
(var, term) exists in self.variables — an engine constructed with no
registered variables can NEVER match any rule, so every wired-path
fuzzy task returned no_match/certainty 0. The engine now ships with the
standard domain variables (temperature, pressure — the vocabulary of
every fuzzy record in memory/state_*.pkl and the training corpus) while
add_variable still allows registration of anything else.
"""
import os
import sys
import unittest

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FUZZY_DIR = os.path.join(_PROJ_ROOT, "reasoning_engine", "fuzzy_logic")
for p in (_PROJ_ROOT, _FUZZY_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from fuzzy_logic_system import Type2FuzzyLogicSystem  # noqa: E402

RULES = [
    {"conditions": [("temperature", "high"), ("pressure", "high")], "output": "increase"},
    {"conditions": [("temperature", "medium"), ("pressure", "normal")], "output": "maintain"},
    {"conditions": [("temperature", "low"), ("pressure", "low")], "output": "decrease"},
]


class TestFuzzyVariableRegistration(unittest.TestCase):
    def test_fresh_engine_matches_standard_domain_rules(self):
        """A freshly constructed engine must be able to fire rules over the
        standard domain vocabulary with no manual registration."""
        eng = Type2FuzzyLogicSystem()
        out = eng.evaluate({"temperature": 85.0, "pressure": 110.0}, RULES)
        self.assertNotEqual(out["result"], "no_match",
                            "fresh engine returned no_match — variables not registered")
        self.assertGreater(out["certainty"], 0.0)
        self.assertEqual(out["result"], "increase")

    def test_unknown_variable_still_no_match(self):
        """Terms/variables outside any registered vocabulary must still
        legitimately produce no_match — registration must not mask
        genuinely unknown inputs."""
        eng = Type2FuzzyLogicSystem()
        out = eng.evaluate({"humidity": 50.0}, RULES)
        self.assertEqual(out["result"], "no_match")

    def test_add_variable_override_still_works(self):
        eng = Type2FuzzyLogicSystem()
        self.assertIn("temperature", eng.variables)
        # custom registration path stays intact
        from fuzzy_logic_system import TriangularMembership
        eng.add_variable("vibration", {"high": TriangularMembership("high", 8.0, 9.0, 10.0)})
        self.assertIn("vibration", eng.variables)


if __name__ == "__main__":
    unittest.main()
