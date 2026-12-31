"""
Integration tests for DianaAdapter (Phase 1).
"""

import unittest
from unittest.mock import MagicMock
import sys
import os

# Import the in-repo package (installed by `pip install -e .`, see pyproject).
# The old hardcoded sys.path.append to the lee-home dev-tree pointed at a
# DIVERGED copy and, with conftest's path guard, is why these 14 adapter-
# contract tests silently skipped in CI (kit+carl stranger-check 12-31).
from foxcore.adapters.diana_adapter import DianaAdapter

class TestDianaAdapter(unittest.TestCase):
    def setUp(self):
        # Mock the orchestrator and its nested components
        self.mock_orchestrator = MagicMock()
        self.mock_cog_sys = MagicMock()
        self.mock_orchestrator.cognitive_system = self.mock_cog_sys
        
        # Setup sub-components for mocks
        self.mock_cog_sys.diagnostics = MagicMock()
        self.mock_cog_sys.skill_registry = MagicMock()
        self.mock_cog_sys.process_integrity = MagicMock()
        
        self.adapter = DianaAdapter(self.mock_orchestrator)

    def test_capabilities_list(self):
        self.assertIn("run_diagnostics", self.adapter.capabilities)
        self.assertIn("list_skills", self.adapter.capabilities)
        self.assertIn("process_integrity_status", self.adapter.capabilities)

    def test_run_diagnostics(self):
        self.mock_cog_sys.diagnostics.run_self_test.return_value = {"all_clear": True}
        result = self.adapter.execute("run_diagnostics", {})
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["result"]["all_clear"], True)

    def test_list_skills(self):
        self.mock_cog_sys.skill_registry.list_all.return_value = ["skill1", "skill2"]
        result = self.adapter.execute("list_skills", {})
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["skills"], ["skill1", "skill2"])

    def test_reject_register_skill(self):
        # Requirement 2.2: reject register_skill over the message bus
        result = self.adapter.execute("list_skills", {"command": "register_skill"})
        self.assertEqual(result["status"], "failed")
        self.assertIn("not allowed", result["error"])

    def test_process_integrity_status(self):
        self.mock_cog_sys.process_integrity.status.return_value = {"integrity": 1.0}
        result = self.adapter.execute("process_integrity_status", {})
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["result"]["integrity"], 1.0)

    def test_cognitive_state_storage(self):
        # Test store
        self.adapter.execute("store_cognitive_state", {"name": "test_key", "state": {"val": 42}})
        self.mock_cog_sys.store_state.assert_called_with("test_key", "adapter_sync", {}, {"val": 42})

        # Test retrieve
        self.mock_cog_sys.retrieve_cognitive_state.return_value = {"val": 42}
        result = self.adapter.execute("retrieve_cognitive_state", {"name": "test_key"})
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["state"]["val"], 42)

    def test_get_status(self):
        status = self.adapter.get_status()
        self.assertEqual(status["compucore_bridge"], "active")
        self.assertTrue(status["orchestrator_connected"])

    def test_unknown_action(self):
        result = self.adapter.execute("invalid_action", {})
        self.assertEqual(result["status"], "failed")
        self.assertIn("capability list", result["error"])

if __name__ == "__main__":
    unittest.main()
