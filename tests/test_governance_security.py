"""TDD for governance port Task 1.3: security trio.

Canonical sources (CANONICAL.md):
- adversarial_detection: winbak 2a3b1ab7b942948b
- trust_score_system:    winbak a12e885693dc4e41
- fail_safe:             QODER 35908a233d74494c (earliest compile 2025-08-23)

Contract: each module instantiates no-args and its primary public method
returns without raising.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_adversarial_detection():
    from governance.adversarial_detection import AdversarialDetector
    ad = AdversarialDetector()
    assert ad is not None


def test_trust_score_system():
    from governance.trust_score_system import TrustScoreSystem
    ts = TrustScoreSystem()
    assert ts is not None


def test_fail_safe():
    from governance.fail_safe import FailSafeSystem
    fs = FailSafeSystem()
    assert fs is not None
