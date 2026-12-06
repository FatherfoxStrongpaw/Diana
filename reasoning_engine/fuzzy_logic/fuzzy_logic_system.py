

class FuzzyLogicSystem:
    """A fuzzy logic system for approximate reasoning"""

    def __init__(self):
        self.name = "Fuzzy Logic System"
        self.description = "Performs approximate reasoning using fuzzy logic"

    def evaluate(self, inputs, rules):
        """Evaluate fuzzy rules with given inputs"""
        # Delegate to Type2FuzzyLogicSystem for backward compatibility
        type2_system = Type2FuzzyLogicSystem()
        return type2_system.evaluate(inputs, rules)

    def create_fuzzy_set(self, name, membership_function):
        """Create a fuzzy set with given membership function"""
        # Placeholder implementation
        return "fuzzy_set_created"


"""Type-2 Fuzzy Logic System for Diana_v3 with uncertainty handling"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple, Callable, Any
import warnings

@dataclass
class FuzzyRule:
    """A fuzzy rule with conditions and output"""
    conditions: List[Tuple[str, str]]  # (variable, term)
    output: str

@dataclass
class MembershipFunction:
    """Base class for membership functions"""
    name: str
    params: Dict[str, float]

    def compute(self, x: float) -> float:
        """Compute membership value for input x"""
        raise NotImplementedError


class GaussianMembership(MembershipFunction):
    """Gaussian membership function for Type-2 fuzzy sets"""

    def __init__(self, name: str, center: float, width: float, uncertainty: float = 0.1):
        super().__init__(name, {'center': center, 'width': width, 'uncertainty': uncertainty})
        self.center = center
        self.width = width
        self.uncertainty = uncertainty  # For Type-2 fuzzy sets

    def compute(self, x: float) -> Tuple[float, float]:
        """Compute membership value with uncertainty bounds"""
        # Primary membership function
        primary = np.exp(-0.5 * ((x - self.center) / self.width) ** 2)

        # Uncertainty bounds for Type-2
        upper = np.exp(-0.5 * ((x - (self.center - self.uncertainty)) / self.width) ** 2)
        lower = np.exp(-0.5 * ((x - (self.center + self.uncertainty)) / self.width) ** 2)

        # Ensure bounds are valid
        upper = max(upper, primary)
        lower = min(lower, primary)

        return (lower, upper)


class TriangularMembership(MembershipFunction):
    """Triangular membership function with error handling"""

    def __init__(self, name: str, a: float, b: float, c: float, uncertainty: float = 0.1):
        super().__init__(name, {'a': a, 'b': b, 'c': c, 'uncertainty': uncertainty})

        # Validate parameters
        if a >= b or b >= c:
            warnings.warn(f"Invalid triangular parameters {a},{b},{c} - correcting")
            a, b, c = sorted([a, b, c])

        self.a = a
        self.b = b
        self.c = c
        self.uncertainty = uncertainty

    def compute(self, x: float) -> Tuple[float, float]:
        """Compute triangular membership with uncertainty bounds"""
        # Avoid division by zero
        if self.a == self.b and self.b == self.c:
            return (1.0, 1.0) if x == self.b else (0.0, 0.0)

        # Primary membership function
        if x <= self.a or x >= self.c:
            primary = 0.0
        elif x <= self.b:
            primary = (x - self.a) / (self.b - self.a) if (self.b - self.a) > 0 else 0.0
        else:
            primary = (self.c - x) / (self.c - self.b) if (self.c - self.b) > 0 else 0.0

        # Uncertainty bounds for Type-2
        a_low, b_low, c_low = self.a - self.uncertainty, self.b - self.uncertainty, self.c - self.uncertainty
        a_high, b_high, c_high = self.a + self.uncertainty, self.b + self.uncertainty, self.c + self.uncertainty

        # Compute upper and lower bounds
        if x <= a_low or x >= c_high:
            upper = 0.0
        elif x <= b_low:
            upper = (x - a_low) / (b_low - a_low) if (b_low - a_low) > 0 else 0.0
        else:
            upper = (c_high - x) / (c_high - b_high) if (c_high - b_high) > 0 else 0.0

        if x <= a_high or x >= c_low:
            lower = 0.0
        elif x <= b_high:
            lower = (x - a_high) / (b_high - a_high) if (b_high - a_high) > 0 else 0.0
        else:
            lower = (c_low - x) / (c_low - b_low) if (c_low - b_low) > 0 else 0.0

        # Ensure bounds are valid
        upper = max(upper, primary)
        lower = min(lower, primary)

        return (lower, upper)


class Type2FuzzyLogicSystem:
    """A Type-2 fuzzy logic system for approximate reasoning with uncertainty"""

    def __init__(self):
        self.name = "Type-2 Fuzzy Logic System"
        self.description = "Performs approximate reasoning using Type-2 fuzzy logic with uncertainty handling"
        self.variables = {}  # type: Dict[str, Dict[str, MembershipFunction]]
        self.rules = []  # type: List[FuzzyRule]
        # Register the standard domain vocabulary at construction. Root-cause
        # fix (2026-11-25): an engine with zero registered variables could
        # never fire any rule, so every wired-path fuzzy task returned
        # no_match/certainty 0. temperature/pressure with these terms is the
        # vocabulary of every fuzzy record in memory/state_*.pkl and the
        # training corpus. add_variable() still registers anything else.
        self.add_variable("temperature", {
            "low": GaussianMembership("low", 20.0, 10.0),
            "medium": GaussianMembership("medium", 50.0, 15.0),
            "high": GaussianMembership("high", 80.0, 15.0),
        })
        self.add_variable("pressure", {
            "low": GaussianMembership("low", 40.0, 15.0),
            "normal": GaussianMembership("normal", 100.0, 20.0),
            "high": GaussianMembership("high", 160.0, 25.0),
        })

    def add_variable(self, name: str, terms: Dict[str, MembershipFunction]):
        """Add a linguistic variable with its terms"""
        self.variables[name] = terms

    def add_rule(self, rule: FuzzyRule):
        """Add a fuzzy rule"""
        self.rules.append(rule)

    def evaluate(self, inputs: Dict[str, float], rules: List[Dict]) -> Dict[str, float]:
        """Evaluate fuzzy rules with given inputs using Type-2 logic"""
        # Initialize output
        output = {"result": 0.0, "certainty": 0.0, "type2_uncertainty": 0.0}

        # Process each rule
        firing_strengths = []
        rule_outputs = []

        for rule in rules:
            # Extract conditions and output
            conditions = rule.get('conditions', [])
            rule_output = rule.get('output', 'unknown')

            # Compute firing strength for this rule
            firing_strength = 1.0
            for var_name, term_name in conditions:
                # A condition whose input is missing is UNVERIFIED, not true —
                # an absent input must not leave the rule firing at strength 1.
                if var_name not in inputs:
                    firing_strength = 0.0
                    break
                if var_name in self.variables and term_name in self.variables[var_name]:
                    membership_func = self.variables[var_name][term_name]
                    lower, upper = membership_func.compute(inputs[var_name])
                    # Use geometric mean of bounds as firing strength
                    fs = np.sqrt(lower * upper) if lower > 0 and upper > 0 else 0.0
                    firing_strength = min(firing_strength, fs)

            if firing_strength > 0:
                firing_strengths.append(firing_strength)
                rule_outputs.append((rule_output, firing_strength))

        # If no rules fired, return default
        if not firing_strengths:
            return {"result": "no_match", "certainty": 0.0, "type2_uncertainty": 1.0}

        # Type reduction: convert Type-2 to Type-1 using center-of-sets
        total_weight = sum(firing_strengths)
        if total_weight > 0:
            # Simple weighted average for defuzzification
            output["certainty"] = total_weight / len(rules)  # Normalized firing strength
            output["type2_uncertainty"] = 1.0 - output["certainty"]

            # Simple result based on strongest rule
            strongest_rule = max(rule_outputs, key=lambda x: x[1])
            output["result"] = strongest_rule[0]

        return output

    def create_type2_set(self, name: str, membership_func: MembershipFunction) -> Dict[str, Any]:
        """Create a Type-2 fuzzy set with uncertainty bounds"""
        return {
            "name": name,
            "membership_function": membership_func,
            "type": "type2",
            "uncertainty_model": "interval_type2"
        }
