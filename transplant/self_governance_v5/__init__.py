"""Self-governance organ set — v5 port (2026-12-22).

Donor: diana_v2_canonical_2026-12-06/self_governance (union build:
winbak organs + qoder ethical_guardrails). Donor defects fixed in port:
  D1  donor __init__ imported class names that don't exist in the modules
      (DecisionCategory/AutonomyPolicy/LearningStrategy/ExperienceType/
      Experience/AdaptationTrigger/Rule/RuleAdaptationRecord) — the union
      was never smoke-tested. Imports now match the real classes.
  D2  relative storage_path 'data/ethical_guardrails.json' -> absolute
      under ~/.diana_v3/self_governance/ (explicit paths still win).
  D3  CRLF line terminators -> LF (normalized at copy time).
  D4  raw eval() on rule conditions — port must never eval() strings.
"""
from .autonomy_manager import (
    AutonomyLevel, DecisionType, AutonomousDecision, AutonomyManager,
    create_autonomy_manager)
from .ethical_guardrails import (
    EthicalPrinciple, ViolationSeverity, EthicalRule, EthicalViolation,
    EthicalAssessment, EthicalGuardrails)
from .meta_reinforcement import (
    MetaLearningStrategy, LearningDomain, MetaLearningExperience,
    MetaLearningRule, MetaReinforcementLearning)
from .rule_adaptation import (
    RuleType, AdaptationStrategy, GovernanceRule, RuleViolation,
    AdaptationProposal, RuleAdaptationSystem)
from .operation_validator import (
    ValidationCategory, ValidationSeverity, OperationValidator)

__all__ = [
    "AutonomyLevel", "DecisionType", "AutonomousDecision", "AutonomyManager",
    "create_autonomy_manager",
    "EthicalPrinciple", "ViolationSeverity", "EthicalRule", "EthicalViolation",
    "EthicalAssessment", "EthicalGuardrails",
    "MetaLearningStrategy", "LearningDomain", "MetaLearningExperience",
    "MetaLearningRule", "MetaReinforcementLearning",
    "RuleType", "AdaptationStrategy", "GovernanceRule", "RuleViolation",
    "AdaptationProposal", "RuleAdaptationSystem",
    "ValidationCategory", "ValidationSeverity", "OperationValidator",
]
