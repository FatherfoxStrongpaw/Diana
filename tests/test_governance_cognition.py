"""TDD for governance port Task 1.4: cognition + execution modules.

Canonical sources (CANONICAL.md):
- surprise_detection: winbak 82bd2e3eed42d836 (from reasoning/)
- meta_cognition:     winbak f8c939774d4d43f4 (from core/, FLAGGED: 70L simplified)
- rollback_engine:    qoder  eb57f7e789ed6dda (from execution/, earliest compile)

Contract: each module instantiates no-args; rollback_engine's snapshot
dir defaults to governance/rollback_snapshots/ if the module expects one.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_surprise_detection():
    from governance.surprise_detection import SurpriseDetector
    sd = SurpriseDetector()
    assert sd is not None


def test_meta_cognition():
    from governance.meta_cognition import MetaCognition
    mc = MetaCognition()
    result = mc.self_assess()
    assert isinstance(result, dict)


def test_rollback_engine():
    from governance.rollback_engine import RollbackEngine
    re_ = RollbackEngine()
    assert re_ is not None
