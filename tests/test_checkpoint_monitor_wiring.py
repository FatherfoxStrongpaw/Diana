"""TDD: arm checkpoint_monitor_v5 in her runtime, env-gated (union-port P2).

Same doctrine as DIANA_LEDGER: additive install in
CognitiveIntegrationSystem.__init__, OFF unless DIANA_CHECKPOINT_MONITOR=1,
fail-open (an unavailable monitor can never break reasoning), per-test
root isolated so snapshots never touch her real tree in tests.
"""
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from integration.cognitive_integration import CognitiveIntegrationSystem  # noqa: E402


def test_monitor_off_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("DIANA_CHECKPOINT_MONITOR", raising=False)
    ci = CognitiveIntegrationSystem(memory_dir=str(tmp_path))
    assert ci.checkpoint_monitor is None


def test_monitor_arms_when_gated(tmp_path, monkeypatch):
    monkeypatch.setenv("DIANA_CHECKPOINT_MONITOR", "1")
    monkeypatch.setenv("DIANA_CHECKPOINT_ROOT", str(tmp_path / "rb_root"))
    monkeypatch.setenv("DIANA_CHECKPOINT_INTERVAL", "3600")
    ci = CognitiveIntegrationSystem(memory_dir=str(tmp_path))
    mon = ci.checkpoint_monitor
    assert mon is not None
    assert mon.thread.daemon is True
    assert mon.thread.is_alive()
    # real engine backed by the isolated root
    assert mon.engine.root == str(tmp_path / "rb_root")
    # long interval: nothing fires during the test, but the arm is real
    mon.shutdown()
    assert not mon.thread.is_alive()


def test_monitor_failure_never_breaks_system(tmp_path, monkeypatch):
    monkeypatch.setenv("DIANA_CHECKPOINT_MONITOR", "1")
    monkeypatch.setenv("DIANA_CHECKPOINT_ROOT", str(tmp_path / "rb_root"))
    # force the install to blow up (read-only root)
    monkeypatch.setenv("DIANA_CHECKPOINT_FAIL", "1")
    ci = CognitiveIntegrationSystem(memory_dir=str(tmp_path))
    assert ci is not None  # constructed, whatever the monitor did
