"""TDD for Task 5.1: DianaAdapter honors the v2 FoxcoreIntegratedDiana contract.

Reference: diana_v2_prewipe_qoder/foxcore_integration.py public surface —
create_task, reason, respond, register_agent, get_integration_status,
force_foxcore_reconnection.

Contract: every v2-contract method validates against the manifest whitelist,
writes a reflective-journal entry, and returns a dict with 'status'.
"""
import sys
import os
import tempfile
from unittest.mock import MagicMock

# Import the in-repo package (installed by `pip install -e .`). The old
# sys.path.append to the lee-home dev-tree pointed at a diverged copy and,
# with conftest's path guard, skipped these tests in CI (12-31 fix).
from foxcore.adapters.diana_adapter import DianaAdapter  # noqa: E402


def _adapter(tmpdir):
    orch = MagicMock()
    orch.process_task.return_value = {
        "success": True, "result": 3.14, "governance": {"hooks_fired": 2}}
    a = DianaAdapter(orch)
    a.journal_path = os.path.join(tmpdir, "journal.log")
    a.manifest_path = os.path.join(tmpdir, "manifest.yaml")  # absent → fail-safe
    a.allowed_actions = {"create_task": {}, "reason": {}, "respond": {},
                         "register_agent": {}, "get_integration_status": {}}
    return a, orch


def test_create_task_v2_contract(tmpdir=None):
    import tempfile as tf
    with tf.TemporaryDirectory() as d:
        a, orch = _adapter(d)
        result = a.create_task("t1", "estimate pi", "estimation")
        assert result["status"] == "success"
        assert result["task_key"]
        orch.process_task.assert_called_once()


def test_reason_v2_contract():
    import tempfile as tf
    with tf.TemporaryDirectory() as d:
        a, orch = _adapter(d)
        result = a.reason([{"fact": "x"}], reasoning_mode="hybrid")
        assert result["status"] == "success"
        orch.process_task.assert_called_once()


def test_respond_v2_contract():
    import tempfile as tf
    with tf.TemporaryDirectory() as d:
        a, orch = _adapter(d)
        result = a.respond("hello", context={"user": "lee"})
        assert result["status"] == "success"
        assert "response" in result


def test_register_agent_returns_id():
    import tempfile as tf
    with tf.TemporaryDirectory() as d:
        a, orch = _adapter(d)
        result = a.register_agent("cognitive", ["reasoning", "memory"])
        assert result["status"] == "success"
        assert result["agent_id"].startswith("diana_agent_")


def test_get_integration_status_shape():
    import tempfile as tf
    with tf.TemporaryDirectory() as d:
        a, orch = _adapter(d)
        result = a.get_integration_status()
        assert result["status"] == "success"
        for key in ("diana_components", "governance_hooks", "discriminator",
                    "tasks_processed", "session_id"):
            assert key in result


def test_force_reconnection_reinitializes():
    import tempfile as tf
    with tf.TemporaryDirectory() as d:
        a, orch = _adapter(d)
        result = a.force_foxcore_reconnection()
        assert result["status"] == "success"
        assert result["reconnected"] is True
