"""
Validation Framework - Quality gates for Diana v3 reasoning outputs.

Each validator checks a specific aspect of reasoning quality:
- OutputValidator: structural correctness (types, ranges, required fields)
- ConsistencyValidator: cross-engine agreement when multiple engines solve the same task
- DriftDetector: tracks whether output distributions shift over time
"""

import sys
from pathlib import Path
import torch
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

# Ensure sibling modules are importable
_val_dir = str(Path(__file__).resolve().parent)
_proj_root = str(Path(_val_dir).parent)
for _subdir in ['core/xlstm', 'memory_system',
                'reasoning_engine/bayesian', 'reasoning_engine/genetic_algorithm',
                'reasoning_engine/fuzzy_logic', 'reasoning_engine/monte_carlo']:
    _full = str(Path(_proj_root, _subdir))
    if _full not in sys.path:
        sys.path.insert(0, _full)


@dataclass
class ValidationResult:
    """Result of a single validation check"""
    validator_name: str
    passed: bool
    score: float  # 0-1 quality score
    message: str
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=datetime.now().isoformat)


@dataclass
class ValidationReport:
    """Aggregated report from multiple validators"""
    checks: List[ValidationResult] = field(default_factory=list)
    
    @property
    def overall_passed(self) -> bool:
        return all(c.passed for c in self.checks)
    
    @property
    def average_score(self) -> float:
        if not self.checks:
            return 0.0
        return sum(c.score for c in self.checks) / len(self.checks)
    
    def add_check(self, result: ValidationResult):
        self.checks.append(result)


class OutputValidator:
    """Validates structural correctness of reasoning engine outputs"""

    # Expected output shapes per engine
    EXPECTED_FIELDS = {
        'bayesian': ['confidence'],
        'genetic': ['best_fitness', 'best_individual'],
        'fuzzy': ['output', 'certainty_score'],
        'monte_carlo': ['statistics']  # SimulationResult has this
    }

    def validate(self, engine: str, result: Any) -> ValidationResult:
        """Validate that an engine's output has the expected structure"""
        issues = []
        score = 1.0

        if result is None:
            return ValidationResult(
                validator_name='output_structure',
                passed=False,
                score=0.0,
                message=f'{engine}: result is None'
            )

        # Handle SimulationResult objects (monte_carlo)
        if hasattr(result, 'statistics'):
            # It's a SimulationResult-like object — check required attrs
            for attr in ['statistics', 'confidence_intervals', 'execution_time']:
                if not hasattr(result, attr):
                    issues.append(f'missing {attr}')
                    score -= 0.25
        elif isinstance(result, dict):
            # Check for expected fields
            expected = self.EXPECTED_FIELDS.get(engine, [])
            missing = [f for f in expected if f not in result]
            if missing:
                issues.append(f'missing fields: {missing}')
                score -= 0.2 * len(missing)

        # Check numeric ranges
        if isinstance(result, dict):
            for key, val in result.items():
                if isinstance(val, (int, float)):
                    if np.isnan(val) or np.isinf(val):
                        issues.append(f'{key} is {val}')
                        score -= 0.3

        passed = len(issues) == 0
        return ValidationResult(
            validator_name='output_structure',
            passed=passed,
            score=max(score, 0.0),
            message=f"{engine}: {'OK' if passed else '; '.join(issues)}",
            details={'issues': issues}
        )


class ConsistencyValidator:
    """Checks whether multiple engines agree on the same task"""

    def validate(self, results: List[Dict[str, Any]]) -> ValidationResult:
        """
        Given results from multiple engines solving similar tasks,
        check if they converge toward similar conclusions.
        
        Each item in results should have: {'engine': str, 'result': Any, 'confidence': float}
        """
        if len(results) < 2:
            return ValidationResult(
                validator_name='cross_engine_consistency',
                passed=True,
                score=1.0,
                message='Insufficient engines for comparison (need >= 2)',
                details={'count': len(results)}
            )

        # Extract confidence/quality scores from each engine
        confidences = []
        for r in results:
            conf = r.get('confidence', None)
            if conf is None and 'result' in r:
                res = r['result']
                if isinstance(res, dict):
                    conf = res.get('confidence', res.get('certainty_score', 0.5))
            if conf is not None:
                confidences.append(float(conf))

        if len(confidences) < 2:
            return ValidationResult(
                validator_name='cross_engine_consistency',
                passed=True,
                score=1.0,
                message='Could not extract comparable scores from engines',
                details={'confidences': confidences}
            )

        # Check spread - low variance = good agreement
        mean_conf = np.mean(confidences)
        std_conf = np.std(confidences)
        
        # Score: lower spread is better
        score = max(1.0 - std_conf, 0.0)
        passed = std_conf < 0.3  # engines should agree within 0.3

        return ValidationResult(
            validator_name='cross_engine_consistency',
            passed=passed,
            score=score,
            message=f"Mean confidence={mean_conf:.2f}, spread={std_conf:.2f}",
            details={
                'confidences': confidences,
                'mean': float(mean_conf),
                'std': float(std_conf)
            }
        )


class DriftDetector:
    """Tracks whether output distributions shift over time"""

    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.history: Dict[str, List[float]] = {
            'bayesian': [],
            'genetic': [],
            'fuzzy': [],
            'monte_carlo': []
        }

    def record(self, engine: str, score: float):
        """Record a quality score for an engine"""
        self.history[engine].append(score)
        # Keep only recent window
        if len(self.history[engine]) > self.window_size:
            self.history[engine] = self.history[engine][-self.window_size:]

    def check_drift(self, threshold: float = 0.2) -> List[ValidationResult]:
        """Check each engine for distributional drift"""
        results = []
        
        for engine, scores in self.history.items():
            if len(scores) < 10:
                results.append(ValidationResult(
                    validator_name=f'drift_{engine}',
                    passed=True,
                    score=1.0,
                    message=f'{engine}: insufficient data ({len(scores)} samples)',
                    details={'samples': len(scores)}
                ))
                continue

            # Compare first half vs second half mean
            mid = len(scores) // 2
            first_half = np.mean(scores[:mid])
            second_half = np.mean(scores[mid:])
            drift = abs(second_half - first_half)

            passed = drift < threshold
            score = max(1.0 - (drift / threshold), 0.0) if threshold > 0 else 1.0

            results.append(ValidationResult(
                validator_name=f'drift_{engine}',
                passed=passed,
                score=float(score),
                message=f"{engine}: drift={drift:.3f} (first_half={first_half:.3f}, second_half={second_half:.3f})",
                details={
                    'samples': len(scores),
                    'first_half_mean': float(first_half),
                    'second_half_mean': float(second_half),
                    'drift': float(drift)
                }
            ))

        return results


class ValidationPipeline:
    """
    Runs all validators in sequence and produces a report.
    
    Use this as the quality gate before accepting reasoning outputs
    into xLSTM memory storage.
    """

    def __init__(self):
        self.output_validator = OutputValidator()
        self.consistency_validator = ConsistencyValidator()
        self.drift_detector = DriftDetector()

    def validate_single(self, engine: str, result: Any) -> ValidationReport:
        """Validate a single reasoning output"""
        report = ValidationReport()
        
        # Structural check
        struct_check = self.output_validator.validate(engine, result)
        report.add_check(struct_check)

        return report

    def validate_batch(self, results: List[Dict[str, Any]]) -> ValidationReport:
        """Validate a batch of reasoning outputs from multiple engines"""
        report = ValidationReport()

        # Individual structural checks
        for r in results:
            engine = r.get('engine', 'unknown')
            result_data = r.get('result')
            struct_check = self.output_validator.validate(engine, result_data)
            report.add_check(struct_check)

            # Record for drift detection
            if isinstance(result_data, dict):
                quality = result_data.get('confidence', 
                          result_data.get('certainty_score', 0.5))
                self.drift_detector.record(engine, float(quality))

        # Cross-engine consistency
        consistency_check = self.consistency_validator.validate(results)
        report.add_check(consistency_check)

        # Drift detection
        drift_checks = self.drift_detector.check_drift()
        for dc in drift_checks:
            report.add_check(dc)

        return report

    def gate(self, engine: str, result: Any, min_score: float = 0.6) -> bool:
        """
        Simple pass/fail gate - returns True if output quality meets threshold.
        
        Use this before storing results in xLSTM memory to filter out low-quality outputs.
        """
        report = self.validate_single(engine, result)
        return report.average_score >= min_score and report.overall_passed
