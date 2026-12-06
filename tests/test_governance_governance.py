"""TDD for governance port Task 1.5: self-governance + optimization five.

Canonical sources (CANONICAL.md):
- autonomy_manager:      winbak 3a23ba1c4627accf (self_governance/)
- rule_adaptation:       winbak 4e11e8f8c04c6e06 (self_governance/)
- meta_reinforcement:    winbak 302544c2e3d6c896 (self_governance/)
- reinforcement_learning: winbak e609941f5eb14699 (optimization/, tie-win)
- reinforcement_trainer: winbak 72f01f306c574fca (training/, tie-win)

Contract: each instantiates no-args.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_autonomy_manager():
    from governance.autonomy_manager import AutonomyManager
    assert AutonomyManager() is not None


def test_rule_adaptation():
    from governance.rule_adaptation import RuleAdaptationSystem
    assert RuleAdaptationSystem() is not None


def test_meta_reinforcement():
    from governance.meta_reinforcement import MetaReinforcementLearning
    assert MetaReinforcementLearning() is not None


def test_reinforcement_learning():
    from governance.reinforcement_learning import ReinforcementLearningOptimizer
    assert ReinforcementLearningOptimizer() is not None


def test_reinforcement_trainer():
    from governance.reinforcement_trainer import ReinforcementTrainer
    assert ReinforcementTrainer() is not None
