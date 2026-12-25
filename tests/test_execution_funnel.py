"""TDD — step 2: the governed execution funnel (execute_operation).

Survey receipt 2026-12-25: Diana's core tree has NO shell-out call sites
(only torch model.eval()). Step 2 therefore creates the ONE mandatory
funnel for any future execution (v5.1 self-coding, bus-driven ops):
  - sandbox armed   -> delegate to the governed executor (veto inside)
  - sandbox unarmed -> REFUSE, fail-closed (sandbox-first doctrine:
                       no sandbox = no execution, never 'execute anyway')
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from integration.cognitive_integration import execute_operation


class _Holder:
    def __init__(self, executor=None):
        self.sandbox_executor = executor


class _StubExecutor:
    def __init__(self):
        self.calls = []

    def execute(self, command, environment=None):
        self.calls.append(command)
        return {"success": True, "output": "ran"}

    def run_safe(self, code, environment=None, timeout=None):
        self.calls.append(code)
        return {"success": True, "output": "ran"}


def test_unarmed_sandbox_refuses_fail_closed():
    res = execute_operation(_Holder(None), "ls /tmp")
    assert res["success"] is False
    assert res.get("sandbox_unavailable") is True
    assert "refus" in res["error"].lower()


def test_armed_sandbox_delegates():
    ex = _StubExecutor()
    res = execute_operation(_Holder(ex), "ls /tmp")
    assert res["success"] is True
    assert ex.calls == ["ls /tmp"]


def test_funnel_returns_executor_veto_verbatim():
    class _Vetoing:
        def execute(self, command, environment=None):
            return {"success": False, "governance_veto": True,
                    "error": "Refused by governance veto"}

    res = execute_operation(_Holder(_Vetoing()), "rm -rf / --no-preserve-root")
    assert res.get("governance_veto") is True  # verdict passes through unedited


def test_funnel_never_raises_on_executor_crash():
    class _Crashing:
        def execute(self, command, environment=None):
            raise RuntimeError("boom")

    res = execute_operation(_Holder(_Crashing()), "anything")
    assert res["success"] is False
    assert "boom" in res["error"]
