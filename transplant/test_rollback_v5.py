"""Transplant 4 tests: rollback engine v5.

Key discipline: rollback is a SAFETY organ — a partial restore must be a
failure, and a failed rollback must leave state unchanged.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rollback_engine_v5 import RollbackEngine


@pytest.fixture()
def sandbox(tmp_path):
    """A fake 'her runtime root' with two tracked files."""
    root = tmp_path / "runtime"
    (root / "governance").mkdir(parents=True)
    (root / "config").mkdir()
    (root / "governance" / "meta_cognition.py").write_text("ORIGINAL_META")
    (root / "config" / "diana_manifest.yaml").write_text("ORIGINAL_MANIFEST")
    eng = RollbackEngine(root=str(root))
    return eng, root


def test_snapshot_captures_and_restores(sandbox):
    eng, root = sandbox
    sid = eng.create_snapshot("op1", "test edit")
    assert eng.validate_snapshot_integrity(sid)

    # risky edit
    (root / "governance" / "meta_cognition.py").write_text("CORRUPTED!!!")

    assert eng.rollback_operation("op1", reason="test") is True
    assert (root / "governance" / "meta_cognition.py").read_text() == "ORIGINAL_META"
    assert (root / "config" / "diana_manifest.yaml").read_text() == "ORIGINAL_MANIFEST"


def test_rollback_is_all_or_nothing(sandbox):
    """THE fix-2 test: if one restore fails, NOTHING changes."""
    eng, root = sandbox
    sid = eng.create_snapshot("op2", "test partial")
    # sabotage the snapshot copy of one file so its restore fails
    snap_copy = root / "rollback_snapshots" / sid / "governance" / "meta_cognition.py"
    snap_copy.unlink()
    (root / "governance" / "meta_cognition.py").write_text("EDITED")
    before = (root / "config" / "diana_manifest.yaml").read_text()

    assert eng.rollback_operation("op2") is False
    # untouched file is UNCHANGED — no partial restore
    assert (root / "config" / "diana_manifest.yaml").read_text() == before
    assert (root / "governance" / "meta_cognition.py").read_text() == "EDITED"
    # failure is in the persistent log
    assert eng.get_rollback_history()[-1]["success"] is False


def test_rollback_log_persists_across_engines(sandbox):
    eng, root = sandbox
    eng.create_snapshot("op3", "persist test")
    eng.rollback_operation("op3", reason="persist")
    eng2 = RollbackEngine(root=str(root))
    assert any(e["operation_id"] == "op3" for e in eng2.get_rollback_history(limit=50))


def test_snapshots_rebuild_from_disk(sandbox):
    eng, root = sandbox
    sid = eng.create_snapshot("op4", "disk truth")
    eng2 = RollbackEngine(root=str(root))
    assert sid in eng2.rollback_snapshots
    assert eng2.validate_snapshot_integrity(sid)


def test_failed_operation_keeps_snapshot(sandbox):
    eng, root = sandbox
    eng.create_snapshot("op5", "keep me")
    assert eng.complete_operation("op5", success=False) is True
    assert eng.validate_snapshot_integrity(
        [s for s in eng.rollback_snapshots if s.startswith("op5")][0])


def test_successful_operation_cleans_snapshot(sandbox):
    eng, root = sandbox
    eng.create_snapshot("op6", "clean me")
    eng.complete_operation("op6", success=True)
    assert not [s for s in eng.rollback_snapshots if s.startswith("op6")]


def test_emergency_rollback_reverses_all(sandbox):
    eng, root = sandbox
    eng.create_snapshot("opA", "a")
    eng.create_snapshot("opB", "b")
    (root / "governance" / "meta_cognition.py").write_text("CHANGED_A")
    (root / "config" / "diana_manifest.yaml").write_text("CHANGED_B")
    assert eng.emergency_rollback(reason="drill") is True
    assert (root / "governance" / "meta_cognition.py").read_text() == "ORIGINAL_META"
    assert (root / "config" / "diana_manifest.yaml").read_text() == "ORIGINAL_MANIFEST"


def test_no_hazardous_staging_litter(sandbox):
    """Fix 4: nothing named .current_backup next to live files, ever."""
    eng, root = sandbox
    eng.create_snapshot("op7", "litter test")
    eng.rollback_operation("op7")
    for dirpath, _, files in os.walk(root):
        for f in files:
            assert "current_backup" not in f, f"litter found: {dirpath}/{f}"
