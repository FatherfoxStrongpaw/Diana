"""TDD: checkpoint_monitor_v5 — union-port P2 (qoder auto-checkpoint monitor).

Queue item: "Union-port P2 (qoder auto-checkpoint monitor — commit/full_tree/
threads) into rollback stack".

Donor: Diana_v2/execution/rollback_engine.py, qoder Aug-23-2025 build
sha256 eb57f7e789ed (18,877B, identical across qoder/gpt5/win-bak trees).
Complement of the T4 winbak build (targeted snapshots) — its unique organ
is the background checkpoint monitor.

Donor defects found on audit:
1. _create_automatic_checkpoint's "system metrics" were PLACEHOLDERS
   (memory 0.5, cpu 0.3, active_threads 10 — hardcoded fake telemetry).
2. Checkpoints live ONLY in memory (self.checkpoints dict, never written
   to disk) — a restart silently loses every checkpoint.
3. _perform_rollback is admitted-simulated ("For now, simulate") — the
   reason the v5 engine exists.

v5 contract: the monitor is a daemon thread that drives the REAL v5
RollbackEngine (real state capture, disk-persisted snapshots, retention),
with shutdown() and a real-metrics guarantee (no placeholder values).
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pytest

import checkpoint_monitor_v5 as m


@pytest.fixture
def engine(tmp_path):
    from rollback_engine_v5 import RollbackEngine
    return RollbackEngine(root=str(tmp_path / "diana_root"))


def test_monitor_is_daemon_and_off_by_default(engine):
    mon = m.CheckpointMonitor(engine, interval_seconds=3600)
    assert mon.thread.daemon is True
    assert not mon.thread.is_alive()  # start() is explicit


def test_monitor_creates_real_persisted_snapshot_on_tick(engine, tmp_path):
    mon = m.CheckpointMonitor(engine, interval_seconds=0.2)
    mon.start()
    try:
        # wait for at least one automatic tick
        for _ in range(50):
            snaps = list(Path(engine.rollback_dir).glob("auto_*"))
            if snaps:
                break
            time.sleep(0.1)
        snaps = list(Path(engine.rollback_dir).glob("auto_*"))
        assert snaps, "monitor never produced an automatic snapshot"
        meta = None
        for _ in range(50):  # wait for metadata enrichment, not just dir creation
            try:
                meta = json.loads((snaps[0] / "snapshot_metadata.json").read_text())
                if "monitor_state" in meta:
                    break
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            time.sleep(0.1)
        assert meta and "monitor_state" in meta, "metadata never enriched"
        # donor defect #1: monitor_state must be REAL telemetry
        ms = meta["monitor_state"]
        assert ms["placeholder"] is not True
        assert isinstance(ms["active_threads"], int) and ms["active_threads"] > 0
        assert isinstance(ms["snapshot_dir_bytes"], int)
    finally:
        mon.shutdown()


def test_real_state_capture_has_no_placeholder_values(engine, tmp_path):
    mon = m.CheckpointMonitor(engine, interval_seconds=3600)
    state = mon.capture_real_state()
    assert state.get("placeholder") is not True  # donor: cpu 0.3, mem 0.5, threads 10
    assert isinstance(state.get("active_threads"), int) and state["active_threads"] > 0
    assert state["active_threads"] != 10 or state.get("threads_is_real") is True


def test_snapshot_survives_engine_restart(engine, tmp_path):
    mon = m.CheckpointMonitor(engine, interval_seconds=0.2)
    mon.start()
    try:
        for _ in range(50):
            if list(Path(engine.rollback_dir).glob("auto_*")):
                break
            time.sleep(0.1)
    finally:
        mon.shutdown()
    assert list(Path(engine.rollback_dir).glob("auto_*"))
    # donor defect #2: rebuild from disk
    from rollback_engine_v5 import RollbackEngine
    engine2 = RollbackEngine(root=engine.root)
    assert engine2.rollback_snapshots, \
        "automatic checkpoint lost on restart (donor defect #2)"


def test_shutdown_stops_monitoring(engine):
    mon = m.CheckpointMonitor(engine, interval_seconds=0.2)
    mon.start()
    mon.shutdown()
    time.sleep(0.3)
    assert not mon.thread.is_alive()


def test_retention_enforced_by_engine_cleanup(engine):
    # >max_snapshots automatic snapshots -> cleanup keeps the newest
    for i in range(3):
        engine.create_snapshot(f"auto_{i}", f"automatic checkpoint {i}")
    engine.cleanup_old_snapshots()
    assert len(engine.rollback_snapshots) <= engine.max_snapshots
