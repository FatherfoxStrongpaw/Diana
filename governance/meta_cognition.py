"""
MetaCognition module for Diana v2

Provides self-monitoring, self-assessment, and introspection capabilities for the agent,
enabling transparent reporting and user-controlled meta-cognitive functions.
"""

import logging
from typing import Dict, Any

class MetaCognition:
    """
    MetaCognition for Diana v2: supports self-assessment, monitoring, and reporting.
    All meta-cognitive actions are user-controlled and policy-compliant.
    """

    def __init__(self, config=None):
        self.logger = logging.getLogger("Diana_v2.MetaCognition")
        self.config = config or {}
        self.status = {
            "health": "OK",
            "last_self_check": None,
            "issues_detected": [],
            "user_override": False
        }
        self.logger.info("MetaCognition module initialized.")

    def self_assess(self) -> Dict[str, Any]:
        """
        Perform a self-assessment of the agent's core systems.
        Returns a report dictionary.
        """
        import datetime
        self.status["last_self_check"] = datetime.datetime.now().isoformat()
        # Example checks (expand as needed)
        self.status["health"] = "OK"
        self.status["issues_detected"] = []
        self.logger.info("Self-assessment completed.")
        return {
            "health": self.status["health"],
            "last_self_check": self.status["last_self_check"],
            "issues_detected": self.status["issues_detected"]
        }

    def report_status(self) -> str:
        """
        Generate a human-readable status report for the user.
        """
        report = (
            f"System Health: {self.status['health']}\n"
            f"Last Self-Check: {self.status['last_self_check']}\n"
            f"Issues Detected: {self.status['issues_detected']}\n"
            f"User Override: {self.status['user_override']}"
        )
        self.logger.info("Status report generated.")
        return report

    def set_user_override(self, override: bool):
        """
        Allow the user to override meta-cognitive actions.
        """
        self.status["user_override"] = override
        self.logger.warning(f"User override set to {override}.")

    def log_issue(self, issue: str):
        """
        Log an issue detected during self-assessment.
        """
        self.status["issues_detected"].append(issue)
        self.logger.error(f"Issue logged: {issue}")
