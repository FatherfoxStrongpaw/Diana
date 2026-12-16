"""TDD for Task 1.6: governance hooks wired into CognitiveOrchestrator.

Contract (fail-open):
- process_task result carries result['governance'] metadata when hooks run
- orchestrator.governance_events records every hook firing
- a governance module failure must NEVER break the cognitive path
  (simulated by monkeypatching a hook to raise)
- params['irreversible']=True consults FailSafeSystem before execution
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cognitive_architecture.orchestrator import CognitiveOrchestrator  # noqa: E402


def _orchestrator(tmp_path):
    return CognitiveOrchestrator(
        memory_dir=str(tmp_path / "memory"),
        checkpoint_dir=str(tmp_path / "checkpoints"),
    )


def test_process_task_records_governance_event(tmp_path):
    orch = _orchestrator(tmp_path)
    result = orch.process_task("estimate pi", {}, task_type="estimation")
    assert "governance" in result
    assert result["governance"]["hooks_fired"] >= 1
    assert len(orch.governance_events) >= 1


def test_governance_failure_does_not_break_task(tmp_path, monkeypatch):
    orch = _orchestrator(tmp_path)
    # Vacuity guard (audit concern 3): the test is meaningless if no hooks loaded
    assert len(orch._governance_hooks) >= 3
    # Simulate a governance module blowing up mid-hook — including the trust
    # hook's get_trust_report, which the original test failed to patch
    def boom(*a, **k):
        raise RuntimeError("governance exploded")
    for name in list(orch._governance_hooks):
        monkeypatch.setattr(orch._governance_hooks[name], "analyze_input", boom, raising=False)
        monkeypatch.setattr(orch._governance_hooks[name], "evaluate_safety", boom, raising=False)
        monkeypatch.setattr(orch._governance_hooks[name], "self_assess", boom, raising=False)
        monkeypatch.setattr(orch._governance_hooks[name], "get_trust_report", boom, raising=False)
    result = orch.process_task("estimate pi", {}, task_type="estimation")
    # The task still completes
    assert result.get("success") is True or "error" not in result
    # The failure is recorded, not silent
    assert any(e.get("error") for e in orch.governance_events)


def test_irreversible_action_requires_approval_path(tmp_path):
    orch = _orchestrator(tmp_path)
    # file_system action type triggers the built-in REQUIRE_APPROVAL rule
    result = orch.process_task(
        "modify system config", {},
        task_type="estimation",
        params={"irreversible": True, "action_type": "file_system"},
    )
    gate = [e for e in orch.governance_events if e.get("hook") == "fail_safe_gate"]
    assert gate, "fail_safe gate did not fire"
    assert result["governance"].get("requires_approval") is True


def test_irreversible_block_aborts_before_execution(tmp_path, monkeypatch):
    orch = _orchestrator(tmp_path)
    # Mock a BLOCK verdict and verify the task is refused WITHOUT executing
    from governance import fail_safe as fs_mod
    monkeypatch.setattr(
        orch._governance_hooks["fail_safe"], "evaluate_safety",
        lambda action, context: {
            "action": action, "timestamp": "test",
            "safety_decision": fs_mod.FailSafeAction.BLOCK,
            "safety_level": fs_mod.SafetyLevel.CRITICAL,
            "triggered_rules": [], "risk_score": 1.0,
            "requires_approval": False, "emergency_stop": False,
            "evaluation_time_ms": 0.0, "warnings": [], "recommendations": [],
        },
    )
    result = orch.process_task(
        "wipe everything", {}, task_type="estimation",
        params={"irreversible": True},
    )
    assert result["success"] is False
    assert result["error"] == "governance_blocked"
    assert result["governance"].get("abort") is True
    # Execution never happened — no orchestration metadata, no learner outcome
    assert "orchestration" not in result


def test_irreversible_with_missing_fail_safe_gate_aborts(tmp_path, monkeypatch):
    """Fail-open closure: an IRREVERSIBLE action with no fail_safe gate must
    NOT proceed on a silent log entry — ungated irreversible execution is
    not allowed. A missing gate aborts with a distinct, loud reason."""
    orch = _orchestrator(tmp_path)
    monkeypatch.delitem(orch._governance_hooks, "fail_safe", raising=False)
    result = orch.process_task(
        "wipe everything", {}, task_type="estimation",
        params={"irreversible": True},
    )
    assert result["success"] is False
    assert result["error"] == "governance_blocked"
    assert result["governance"].get("abort") is True
    assert result["governance"].get("abort_reason") == "fail_safe_module_unavailable"
    # Execution never happened
    assert "orchestration" not in result


def test_reversible_tasks_still_fail_open_without_fail_safe(tmp_path, monkeypatch):
    """Non-irreversible tasks are untouched by the gate requirement — the
    doctrine stays: the meatsack gates the irreversible, nothing else."""
    orch = _orchestrator(tmp_path)
    monkeypatch.delitem(orch._governance_hooks, "fail_safe", raising=False)
    result = orch.process_task("estimate pi", {}, task_type="estimation")
    assert result.get("success") is True or "error" not in result


def test_relaxed_strict_flag_restores_fail_open(tmp_path, monkeypatch):
    """DIANA_FAILSAFE_STRICT=0 (local experiments only) restores the old
    fail-open behavior: loud warning recorded, task proceeds. Default is
    strict (test above)."""
    orch = _orchestrator(tmp_path)
    monkeypatch.delitem(orch._governance_hooks, "fail_safe", raising=False)
    monkeypatch.setenv("DIANA_FAILSAFE_STRICT", "0")
    result = orch.process_task(
        "wipe everything", {}, task_type="estimation",
        params={"irreversible": True},
    )
    assert result["governance"].get("abort") is None
    assert any(e.get("hook") == "fail_safe_gate" and e.get("error")
               for e in orch.governance_events)


def test_strict_mode_missing_adversarial_hook_aborts(tmp_path, monkeypatch):
    """Teeth test (FoxCore audit 2026-12-16): adversarial screening fires on
    EVERY task. Under DIANA_FAILSAFE_STRICT (default on) a missing hook must
    abort the task loudly — not silently downgrade the safety envelope while
    hooks_fired just reads lower."""
    orch = _orchestrator(tmp_path)
    monkeypatch.delitem(orch._governance_hooks, "adversarial", raising=False)
    result = orch.process_task("estimate pi", {}, task_type="estimation")
    assert result["success"] is False
    assert result["error"] == "governance_blocked"
    assert result["governance"].get("abort") is True
    assert result["governance"].get("abort_reason") == "adversarial_module_unavailable"
    # Execution never happened
    assert "orchestration" not in result


def test_strict_mode_missing_trust_hook_aborts(tmp_path, monkeypatch):
    """Same contract for the trust hook: under strict, a missing trust
    scoring hook aborts with a distinct, loud reason."""
    orch = _orchestrator(tmp_path)
    monkeypatch.delitem(orch._governance_hooks, "trust", raising=False)
    result = orch.process_task("estimate pi", {}, task_type="estimation")
    assert result["success"] is False
    assert result["error"] == "governance_blocked"
    assert result["governance"].get("abort") is True
    assert result["governance"].get("abort_reason") == "trust_module_unavailable"
    assert "orchestration" not in result


def test_relaxed_mode_missing_screening_hooks_still_fail_open(tmp_path, monkeypatch):
    """DIANA_FAILSAFE_STRICT=0 restores fail-open for the screening hooks:
    task proceeds, the absence is recorded as a loud event."""
    orch = _orchestrator(tmp_path)
    monkeypatch.delitem(orch._governance_hooks, "adversarial", raising=False)
    monkeypatch.delitem(orch._governance_hooks, "trust", raising=False)
    monkeypatch.setenv("DIANA_FAILSAFE_STRICT", "0")
    result = orch.process_task("estimate pi", {}, task_type="estimation")
    assert result.get("success") is True or "error" not in result
    events = [e for e in orch.governance_events
              if e.get("hook") in ("adversarial_gate", "trust_gate") and e.get("error")]
    assert len(events) >= 1
