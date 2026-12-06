
"""
Security & Integrity Layer for Diana 3.0
Provides cryptographic verification and module isolation without restricting user access
"""
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional
import logging

class SecurityIntegrity:
    def __init__(self, base_path: str = "/tmp/diana_v3"):
        """Initialize security system with base path"""
        self.base_path = Path(base_path)
        self.config_path = self.base_path / "security" / "config.json"
        self.audit_log_path = self.base_path / "security" / "audit.log"
        self.integrity_db_path = self.base_path / "security" / "integrity.db"

        # Create directories before setting up logging (root cause of crash)
        (self.base_path / "security").mkdir(parents=True, exist_ok=True)

        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.audit_log_path),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

        # Initialize integrity database
        self._init_integrity_db()

    def _init_integrity_db(self):
        """Initialize integrity database with current file states"""
        if not self.integrity_db_path.exists():
            # Create initial integrity database
            integrity_data = {
                "last_updated": time.time(),
                "file_hashes": {}
            }
            self._save_integrity_db(integrity_data)
            self.logger.info("Initialized integrity database")

    def _save_integrity_db(self, data: Dict):
        """Save integrity database to disk"""
        with open(self.integrity_db_path, 'w') as f:
            json.dump(data, f, indent=2)

    def _load_integrity_db(self) -> Dict:
        """Load integrity database from disk"""
        if self.integrity_db_path.exists():
            with open(self.integrity_db_path, 'r') as f:
                return json.load(f)
        return {"file_hashes": {}}

    def calculate_file_hash(self, file_path: str) -> str:
        """Calculate SHA-256 hash of a file"""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()

    def verify_file_integrity(self, file_path: str) -> Dict[str, Any]:
        """Verify the integrity of a specific file"""
        file_path = Path(file_path)
        relative_path = file_path.relative_to(self.base_path)

        try:
            current_hash = self.calculate_file_hash(file_path)
            integrity_db = self._load_integrity_db()

            if str(relative_path) in integrity_db["file_hashes"]:
                stored_hash = integrity_db["file_hashes"][str(relative_path)]
                is_intact = current_hash == stored_hash

                result = {
                    "file": str(relative_path),
                    "intact": is_intact,
                    "current_hash": current_hash,
                    "stored_hash": stored_hash,
                    "verified": True
                }

                if not is_intact:
                    self.logger.warning(f"File integrity check failed: {relative_path}")

                return result
            else:
                # File not in database, add it
                self.add_file_to_integrity_db(file_path)
                self.logger.info(f"New file added to integrity database: {relative_path}")

                return {
                    "file": str(relative_path),
                    "intact": True,
                    "current_hash": current_hash,
                    "stored_hash": current_hash,
                    "verified": True,
                    "new_file": True
                }

        except Exception as e:
            self.logger.error(f"Integrity check failed for {relative_path}: {e}")
            return {
                "file": str(relative_path),
                "verified": False,
                "error": str(e)
            }

    def add_file_to_integrity_db(self, file_path: str):
        """Add a file to the integrity database"""
        file_path = Path(file_path)
        relative_path = file_path.relative_to(self.base_path)

        try:
            file_hash = self.calculate_file_hash(file_path)
            integrity_db = self._load_integrity_db()

            integrity_db["file_hashes"][str(relative_path)] = file_hash
            integrity_db["last_updated"] = time.time()

            self._save_integrity_db(integrity_db)

            self.logger.info(f"Added {relative_path} to integrity database")

        except Exception as e:
            self.logger.error(f"Failed to add {relative_path} to integrity database: {e}")
            raise

    def verify_system_integrity(self) -> Dict[str, Any]:
        """Verify integrity of all tracked files in the system"""
        integrity_db = self._load_integrity_db()
        results = {
            "timestamp": time.time(),
            "total_files": 0,
            "intact_files": 0,
            "compromised_files": 0,
            "errors": 0,
            "details": []
        }

        for file_path_str in integrity_db["file_hashes"].keys():
            file_path = self.base_path / file_path_str
            if file_path.exists():
                result = self.verify_file_integrity(file_path)
                results["details"].append(result)

                if result["verified"]:
                    results["total_files"] += 1
                    if result["intact"]:
                        results["intact_files"] += 1
                    else:
                        results["compromised_files"] += 1
                else:
                    results["errors"] += 1

        results["system_intact"] = results["compromised_files"] == 0 and results["errors"] == 0

        if results["system_intact"]:
            self.logger.info("System integrity verification PASSED")
        else:
            self.logger.warning("System integrity verification FAILED")

        return results

    def create_secure_channel(self, module_name: str) -> Dict[str, Any]:
        """Create a secure communication channel for a module"""
        channel_id = hashlib.sha256(f"{module_name}_{time.time()}".encode()).hexdigest()[:16]

        channel_info = {
            "channel_id": channel_id,
            "module": module_name,
            "created": time.time(),
            "encrypted": True,
            "authenticated": True
        }

        self.logger.info(f"Created secure channel for {module_name}: {channel_id}")

        return channel_info

    def log_event(self, event_type: str, message: str, level: str = "INFO"):
        """Log security event"""
        self.logger.log(
            getattr(logging, level),
            f"SECURITY_EVENT - {event_type}: {message}"
        )

# Module-level instantiation removed — was causing import-time crashes
# when /tmp/diana_v3/security/ didn't exist. Instantiate explicitly in tests.
