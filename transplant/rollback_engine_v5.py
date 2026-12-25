"""
Rollback Engine v5 — Transplant 4 (2026-12-22)

Donor: diana_v2_canonical_2026-12-06/execution/rollback_engine.py (353 lines,
       2025-11-09 canonical tree, EARLIEST-VERSION RULE honored — verified
       against winbak/qoder only if diff demands; canonical was graded
       REAL-DECLARED in plan §1).

Structure preserved verbatim from the donor where sound. Defects fixed
(every fix justified — no silent "improvements"):
1. Donor hardcoded "c:/Users/Admin/Desktop/Diana_v2" in FOUR places →
   root is a constructor param (env overridable), default her v3 runtime dir.
2. Donor _perform_rollback returned success_count > 0 — a PARTIAL restore
   (1 of 5 files) counted as success. Rollback is a safety organ: partial
   restore is a FAILURE. Now all-or-nothing: every current file is backed
   up before any restore begins; if any restore fails, all current files
   are restored from the pre-rollback backups (reverse phase).
3. Donor rollback_log was memory-only → persisted as JSONL (append,
   O_APPEND + fsync, the T1 ledger discipline).
4. Donor left .current_backup litter next to live files → staged in the
   snapshot dir instead, cleaned on success.
"""
import json
import logging
import os
import shutil
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional

logger = logging.getLogger("Diana_v5.RollbackEngine")


class RollbackEngine:
    """Snapshot-before-risk, all-or-nothing restore, persistent audit log."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, root: Optional[str] = None):
        self.config = config or {}
        self.max_snapshots = self.config.get("max_snapshots", 10)
        self.rollback_retention_days = self.config.get("rollback_retention_days", 7)

        # Fix 1: root is a parameter, never a hardcoded absolute path.
        self.root = root or os.environ.get(
            "DIANA_SRC", "/home/lee/.hermes-playground/projects/diana_v3_src")
        self.rollback_dir = os.path.join(self.root, "rollback_snapshots")
        os.makedirs(self.rollback_dir, exist_ok=True)

        # Fix 3: persistent audit log (append-only JSONL, atomic write).
        self.rollback_log_path = os.path.join(self.rollback_dir, "rollback_log.jsonl")
        self.rollback_log = self._load_log()

        self.rollback_snapshots: Dict[str, Dict[str, Any]] = {}
        self.active_operations: Dict[str, Dict[str, Any]] = {}
        self._reload_snapshots_from_disk()

        logger.info("Rollback Engine v5 initialized (root=%s)", self.root)

    # ------------------------------------------------------------------
    # snapshots
    # ------------------------------------------------------------------

    def create_snapshot(self, operation_id: str, description: str,
                        files_to_backup: Optional[List[str]] = None) -> str:
        snapshot_id = f"{operation_id}_{int(datetime.now().timestamp())}"
        snapshot_path = os.path.join(self.rollback_dir, snapshot_id)
        os.makedirs(snapshot_path, exist_ok=True)

        if files_to_backup is None:
            files_to_backup = [
                "config/diana_manifest.yaml",
                "governance/meta_cognition.py",
                "integration/cognitive_integration.py",
                "scripts/diana_fusion.py",
            ]

        snapshot_data = {
            "snapshot_id": snapshot_id,
            "operation_id": operation_id,
            "description": description,
            "timestamp": datetime.now().isoformat(),
            "files_backed_up": [],
            "system_state": self._capture_system_state(),
        }

        for file_path in files_to_backup:
            full_path = os.path.join(self.root, file_path)
            if not os.path.exists(full_path):
                logger.warning("Snapshot %s: file not found, skipped: %s", snapshot_id, file_path)
                continue
            # Fix 4: preserve directory structure under the snapshot dir —
            # no flat filename mangling (donor's '/'→'_' collides).
            backup_path = os.path.join(snapshot_path, file_path)
            os.makedirs(os.path.dirname(backup_path), exist_ok=True)
            shutil.copy2(full_path, backup_path)
            snapshot_data["files_backed_up"].append(file_path)

        metadata_path = os.path.join(snapshot_path, "snapshot_metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(snapshot_data, f, indent=2)

        self.rollback_snapshots[snapshot_id] = snapshot_data
        self.active_operations[operation_id] = {
            "snapshot_id": snapshot_id,
            "start_time": datetime.now().isoformat(),
            "description": description,
        }
        logger.info("Snapshot created: %s for operation '%s'", snapshot_id, description)
        return snapshot_id

    def _capture_system_state(self) -> Dict[str, Any]:
        return {
            "root": self.root,
            "timestamp": datetime.now().isoformat(),
            "pid": os.getpid(),
        }

    def _reload_snapshots_from_disk(self):
        """Snapshots live on disk; memory index is rebuildable (T1 lesson:
        file is ground truth)."""
        for entry in sorted(os.listdir(self.rollback_dir)):
            meta = os.path.join(self.rollback_dir, entry, "snapshot_metadata.json")
            if os.path.isfile(meta):
                try:
                    with open(meta) as f:
                        self.rollback_snapshots[entry] = json.load(f)
                except (json.JSONDecodeError, OSError):
                    logger.warning("Unreadable snapshot metadata: %s", meta)

    def _load_log(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.rollback_log_path):
            return []
        out = []
        with open(self.rollback_log_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        logger.warning("Skipping corrupt rollback-log line")
        return out

    def _append_log(self, entry: Dict[str, Any]):
        line = json.dumps(entry, sort_keys=True) + "\n"
        fd = os.open(self.rollback_log_path,
                     os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode())
            os.fsync(fd)
        finally:
            os.close(fd)
        self.rollback_log.append(entry)

    # ------------------------------------------------------------------
    # rollback (Fix 2: all-or-nothing)
    # ------------------------------------------------------------------

    def rollback_operation(self, operation_id: str, reason: str = "Automatic rollback") -> bool:
        if operation_id not in self.active_operations:
            logger.error("No active operation found for ID: %s", operation_id)
            return False
        operation_data = self.active_operations[operation_id]
        snapshot_id = operation_data["snapshot_id"]
        if snapshot_id not in self.rollback_snapshots:
            logger.error("No snapshot found for operation: %s", operation_id)
            return False

        logger.warning("Initiating rollback for '%s' - Reason: %s",
                       operation_data["description"], reason)
        success = self._perform_rollback(snapshot_id, operation_id, reason)
        if success:
            del self.active_operations[operation_id]
            logger.info("Rollback completed successfully: %s", operation_id)
        else:
            logger.error("Rollback FAILED (state unchanged): %s", operation_id)
        return success

    def _perform_rollback(self, snapshot_id: str, operation_id: str, reason: str) -> bool:
        snapshot_data = self.rollback_snapshots[snapshot_id]
        snapshot_path = os.path.join(self.rollback_dir, snapshot_id)
        current_backups: Dict[str, str] = {}
        restored: List[str] = []

        # Phase A: stage every current file inside the SNAPSHOT dir (fix 4:
        # no litter beside live files). Abort before touching anything if
        # any source is unreadable.
        try:
            for file_path in snapshot_data["files_backed_up"]:
                target_file = os.path.join(self.root, file_path)
                if os.path.exists(target_file):
                    stage_path = os.path.join(snapshot_path, "current_" +
                                              file_path.replace("/", "_"))
                    shutil.copy2(target_file, stage_path)
                    current_backups[file_path] = stage_path
        except OSError as e:
            logger.error("Rollback aborted before any file touched: %s", e)
            self._append_log({"timestamp": datetime.now().isoformat(),
                              "operation_id": operation_id, "snapshot_id": snapshot_id,
                              "reason": reason, "success": False,
                              "error": f"stage-abort: {e}"})
            return False

        # Phase B: restore; on any failure, reverse what we restored.
        failed = None
        for file_path in snapshot_data["files_backed_up"]:
            backup_file = os.path.join(snapshot_path, file_path)
            target_file = os.path.join(self.root, file_path)
            try:
                if not os.path.exists(backup_file):
                    raise OSError(f"backup missing in snapshot: {file_path}")
                os.makedirs(os.path.dirname(target_file), exist_ok=True)
                tmp = target_file + ".rollback_tmp"
                shutil.copy2(backup_file, tmp)
                os.replace(tmp, target_file)  # atomic per-file
                restored.append(file_path)
            except OSError as e:
                failed = e
                logger.error("Restore failed for %s: %s — reversing", file_path, e)
                break

        if failed is not None:
            for file_path in restored:
                stage = current_backups.get(file_path)
                if stage:
                    try:
                        shutil.copy2(stage, os.path.join(self.root, file_path))
                    except OSError:
                        logger.critical("REVERSE RESTORE FAILED for %s — "
                                        "staged copy preserved at %s", file_path, stage)
            self._append_log({"timestamp": datetime.now().isoformat(),
                              "operation_id": operation_id, "snapshot_id": snapshot_id,
                              "reason": reason, "success": False,
                              "error": str(failed), "reversed": restored})
            return False

        self._append_log({"timestamp": datetime.now().isoformat(),
                          "operation_id": operation_id, "snapshot_id": snapshot_id,
                          "reason": reason, "success": True,
                          "files_restored": restored})
        snapshot_data["rollback_count"] = snapshot_data.get("rollback_count", 0) + 1
        snapshot_data["last_rollback"] = datetime.now().isoformat()
        # clean staged current-copies now that rollback fully succeeded
        for stage in current_backups.values():
            try:
                os.remove(stage)
            except OSError:
                pass
        return True

    def complete_operation(self, operation_id: str, success: bool = True) -> bool:
        if operation_id not in self.active_operations:
            logger.warning("Operation %s not active", operation_id)
            return False
        operation_data = self.active_operations[operation_id]
        if success:
            self._cleanup_snapshot(operation_data["snapshot_id"])
        else:
            logger.warning("Operation %s failed — snapshot preserved", operation_id)
        del self.active_operations[operation_id]
        return True

    def _cleanup_snapshot(self, snapshot_id: str):
        snapshot_path = os.path.join(self.rollback_dir, snapshot_id)
        try:
            if os.path.exists(snapshot_path):
                shutil.rmtree(snapshot_path)
            self.rollback_snapshots.pop(snapshot_id, None)
        except OSError as e:
            logger.warning("Cleanup failed for %s: %s", snapshot_id, e)

    def emergency_rollback(self, reason: str = "Emergency rollback triggered") -> bool:
        logger.critical("EMERGENCY ROLLBACK INITIATED: %s", reason)
        targets = list(self.active_operations.keys())
        success_count = sum(1 for op in targets if self.rollback_operation(op, reason))
        logger.critical("Emergency rollback: %d/%d rolled back", success_count, len(targets))
        return success_count == len(targets) and bool(targets)

    def get_rollback_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        return self.rollback_log[-limit:]

    def get_active_operations(self) -> Dict[str, Any]:
        return {"active_operations": dict(self.active_operations),
                "snapshot_count": len(self.rollback_snapshots),
                "total_operations_tracked": len(self.rollback_log)}

    def cleanup_old_snapshots(self, days_old: Optional[int] = None) -> int:
        days_old = self.rollback_retention_days if days_old is None else days_old
        cutoff = datetime.now() - timedelta(days=days_old)
        cleaned = 0
        for sid, data in list(self.rollback_snapshots.items()):
            try:
                if datetime.fromisoformat(data["timestamp"]) < cutoff:
                    self._cleanup_snapshot(sid)
                    cleaned += 1
            except (KeyError, ValueError):
                continue
        return cleaned

    def validate_snapshot_integrity(self, snapshot_id: str) -> bool:
        if snapshot_id not in self.rollback_snapshots:
            return False
        snapshot_path = os.path.join(self.rollback_dir, snapshot_id)
        if not os.path.isdir(snapshot_path):
            return False
        if not os.path.isfile(os.path.join(snapshot_path, "snapshot_metadata.json")):
            return False
        for file_path in self.rollback_snapshots[snapshot_id]["files_backed_up"]:
            if not os.path.isfile(os.path.join(snapshot_path, file_path)):
                return False
        return True
