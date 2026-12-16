"""Shared task/routing data types for Diana v3's cognitive architecture.

Extracted from orchestrator.py (FoxCore audit 2026-12-16, extraction step 1):
pure DTOs with zero dependencies, imported by both the orchestrator and the
continual-learning module so neither needs sys.path surgery to reach them.
"""
from dataclasses import dataclass, field
from typing import Dict, Any, List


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
