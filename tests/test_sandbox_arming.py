"""TDD — Level-3 seam consolidation step: arm the governed sandbox executor.

Block-7 arming in CIS follows the block-6 convention exactly:
additive, env-gated (DIANA_SANDBOX=1), fail-open, and — new — the executor
SHARES the already-armed OperationValidator instance so there is exactly
ONE governance verdict per operation, never two gates that can disagree.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class _StubHolder:
    def __init__(self, governance=None):
        self.governance = governance


class _StubValidator:
    pass


def test_env_off_arms_nothing(monkeypatch):
    from integration.cognitive_integration import arm_sandbox_executor
    monkeypatch.delenv("DIANA_SANDBOX", raising=False)
    assert arm_sandbox_executor(_StubHolder()) is None


def test_env_on_shares_armed_validator(monkeypatch):
    from integration.cognitive_integration import arm_sandbox_executor
    monkeypatch.setenv("DIANA_SANDBOX", "1")
    shared = _StubValidator()
    holder = _StubHolder({"operation_validator": shared})

    ex = arm_sandbox_executor(holder)

    assert ex is not None
    assert ex.governance_validator is shared  # ONE organ, ONE verdict


def test_env_on_without_governance_still_arms_fail_open(monkeypatch):
    from integration.cognitive_integration import arm_sandbox_executor
    monkeypatch.setenv("DIANA_SANDBOX", "1")
    holder = _StubHolder(None)  # governance never armed

    ex = arm_sandbox_executor(holder)

    assert ex is not None  # fail-open: executor exists, organ resolves lazily
    assert not hasattr(ex, "governance_validator") or \
        ex.governance_validator is not None
