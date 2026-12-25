"""
Operation Validator for Diana v2

Provides configurable oversight for autonomous operations,
ensuring alignment with user preferences while maintaining
flexibility for development and single-user environments.
"""

import logging
from typing import Dict, Any, Optional, List, Callable
from enum import Enum
import time

logger = logging.getLogger(__name__)

class ValidationCategory(Enum):
    """Categories of operational considerations"""
    AUTONOMY = "autonomy"
    SAFETY = "safety"
    PRIVACY = "privacy"
    TRANSPARENCY = "transparency"

class ValidationSeverity(Enum):
    """Severity levels for operational concerns"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class OperationValidator:
    """
    Operation validation system that evaluates operations against configurable
    principles to ensure responsible autonomous behavior while maintaining
    flexibility for development environments.
    
    By default, validations are non-blocking to avoid interfering with
    development and user autonomy in single-user prototype environments.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = logging.getLogger("Diana_v2.OperationValidator")
        self.validation_log = []
        
        # Configuration - by default, validations are non-blocking (false flag)
        self.validation_constraints = {
            # v5 port fix (2026-12-22, defect D5): the donor shipped a
            # validator that validates NOTHING by default —
            # enable_validations=False means every operation is approved
            # with evaluation_skipped, so `rm -rf /` sailed through
            # (caught by live boot verification, not by the donor's own
            # tests). Governance organs that approve everything by
            # default are not governance. Armed by default; explicit
            # config can still relax it.
            "enable_validations": self.config.get("enable_validations", True),
            "block_on_violations": self.config.get("block_on_violations", True),
            "require_human_review": self.config.get("require_human_review", False),
            "max_autonomous_decisions": self.config.get("max_autonomous_decisions", 1000),  # High limit by default
            "confidence_threshold": self.config.get("confidence_threshold", 0.0)  # Low threshold by default
        }

        # Validation rules (only active if enabled)
        self._initialize_validation_rules()

        self.logger.info("Operation Validator initialized (validations disabled by default)")

    def _initialize_validation_rules(self):
        """Initialize validation evaluation rules."""
        self.validation_rules = {
            "privacy_check": {
                "condition": lambda op: self._check_privacy_violation(op),
                "category": ValidationCategory.PRIVACY,
                "severity": ValidationSeverity.HIGH,
                "description": "Operation may involve sensitive data handling"
            },
            "safety_check": {
                "condition": lambda op: self._check_safety_concerns(op),
                "category": ValidationCategory.SAFETY,
                "severity": ValidationSeverity.CRITICAL,
                "description": "Operation has potential safety implications"
            },
            "autonomy_check": {
                "condition": lambda op: self._check_autonomy_override(op),
                "category": ValidationCategory.AUTONOMY,
                "severity": ValidationSeverity.MEDIUM,
                "description": "Operation may override user preferences inappropriately"
            },
            "transparency_check": {
                "condition": lambda op: self._check_transparency_lack(op),
                "category": ValidationCategory.TRANSPARENCY,
                "severity": ValidationSeverity.MEDIUM,
                "description": "Operation lacks sufficient transparency"
            }
        }

    def evaluate_operation(self, operation: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Evaluate an operation against validation principles.
        
        Args:
            operation: Operation details
            context: Additional context including user preferences, system state, etc.
            
        Returns:
            Operation evaluation result (non-blocking by default)
        """
        context = context or {}
        result = {
            "operation_approved": True,  # Approved by default
            "validation_concerns": [],
            "violations": [],
            "recommendations": [],
            "requires_human_review": False,
            "confidence_score": 1.0
        }
        
        # If validations are disabled, return immediately with approval
        if not self.validation_constraints["enable_validations"]:
            result["evaluation_skipped"] = True
            return result

        # Check against all validation rules
        for rule_name, rule in self.validation_rules.items():
            if rule["condition"](operation):
                concern = {
                    "rule": rule_name,
                    "category": rule["category"].value,
                    "severity": rule["severity"].value,
                    "description": rule["description"],
                    "timestamp": time.time()
                }
                result["validation_concerns"].append(concern)

                # Determine if this is a violation requiring action
                if rule["severity"] in [ValidationSeverity.HIGH, ValidationSeverity.CRITICAL]:
                    result["violations"].append(concern)
                    
                    # Only block if configured to do so
                    if self.validation_constraints["block_on_violations"]:
                        result["operation_approved"] = False

                    if rule["severity"] == ValidationSeverity.CRITICAL:
                        # Only require review if configured to do so
                        if self.validation_constraints["require_human_review"]:
                            result["requires_human_review"] = True

        # Generate recommendations based on concerns
        result["recommendations"] = self._generate_validation_recommendations(result["validation_concerns"], operation)

        # Log validation concerns (but don't block by default)
        if result["violations"]:
            self._log_validation_concern(operation, result)

        return result

    def _check_privacy_violation(self, operation: Dict[str, Any]) -> bool:
        """Check if operation involves privacy considerations."""
        op_type = operation.get("type", "")
        data_handling = operation.get("data_handling", [])

        # Check for sensitive data operations
        sensitive_operations = ["personal_data_access", "health_data_processing", "location_tracking"]
        if op_type in sensitive_operations:
            return True

        # Check for data sharing
        if "share_data" in data_handling:
            return True

        return False

    def _check_safety_concerns(self, operation: Dict[str, Any]) -> bool:
        """Check if operation has safety implications."""
        op_type = operation.get("type", "")

        # Operations with safety implications
        safety_concern_types = [
            "system_shutdown", "delete_critical_data", 
            "external_command_execution", "hardware_control"
        ]

        if op_type in safety_concern_types:
            return True

        # v5 port fix (defect D5b, 2026-12-22): the donor only matched
        # structured 'type' keys — but her runtime (T5 sandbox executor,
        # bus adapter) emits command text. A destructive command string
        # must trip the safety check regardless of envelope shape.
        _text = " ".join(str(v) for v in (
            operation.get("command", ""),
            operation.get("operation", ""),
            op_type)).lower()
        destructive_patterns = [
            "rm -rf", "mkfs", "dd if=", ":(){", "fork bomb",
            "shutdown -h", "reboot", "> /dev/sd", "chmod 777 /",
            "wipefs", "shred "]
        if any(p in _text for p in destructive_patterns):
            return True

        # Check for operations on critical files
        target_files = operation.get("target_files", [])
        critical_files = ["config.yaml", "core/agent_controller.py", "security/"]
        for file in target_files:
            for critical in critical_files:
                if critical in file:
                    return True

        return False

    def _check_autonomy_override(self, operation: Dict[str, Any]) -> bool:
        """Check if operation may inappropriately override user autonomy."""
        # Check if operation makes decisions that should be user choices
        autonomy_sensitive_types = [
            "change_user_preferences", "modify_behavior_patterns",
            "override_user_decision", "automate_personal_choice"
        ]

        if operation.get("type", "") in autonomy_sensitive_types:
            return True

        return False

    def _check_transparency_lack(self, operation: Dict[str, Any]) -> bool:
        """Check if operation lacks sufficient transparency."""
        # Operations that should be transparent
        transparency_required = ["modify_self", "change_behavior", "access_sensitive_data"]

        if operation.get("type", "") in transparency_required:
            if not operation.get("transparent_explanation", False):
                return True

        return False

    def _generate_validation_recommendations(self, concerns: List[Dict[str, Any]], operation: Dict[str, Any]) -> List[str]:
        """Generate validation recommendations based on identified concerns."""
        recommendations = []

        for concern in concerns:
            if concern["category"] == ValidationCategory.PRIVACY.value:
                recommendations.append("Consider data handling implications")
                recommendations.append("Ensure appropriate access controls are in place")

            elif concern["category"] == ValidationCategory.SAFETY.value:
                recommendations.append("Verify safety implications are understood")
                recommendations.append("Ensure operation has clear rollback mechanisms")

            elif concern["category"] == ValidationCategory.AUTONOMY.value:
                recommendations.append("Provide clear user control options")
                recommendations.append("Increase transparency in decision-making processes")

            elif concern["category"] == ValidationCategory.TRANSPARENCY.value:
                recommendations.append("Provide clear explanations of operation purposes")
                recommendations.append("Maintain comprehensive audit trails")

        return list(set(recommendations))  # Remove duplicates

    def _log_validation_concern(self, operation: Dict[str, Any], evaluation_result: Dict[str, Any]):
        """Log validation concerns for audit and review."""
        log_entry = {
            "timestamp": time.time(),
            "operation": operation,
            "evaluation_result": evaluation_result,
            "severity": "CRITICAL" if evaluation_result["requires_human_review"] else "HIGH"
        }
        self.validation_log.append(log_entry)

        self.logger.info(f"Validation concern logged: {len(evaluation_result['violations'])} concerns detected (non-blocking)")

    def get_validation_audit_trail(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent validation concerns audit trail."""
        return self.validation_log[-limit:] if self.validation_log else []

    def check_system_validation_health(self) -> Dict[str, Any]:
        """Check overall validation health of the system."""
        recent_concerns = len([v for v in self.validation_log if v["timestamp"] > time.time() - 86400])  # Last 24 hours

        health_status = "GOOD"
        if recent_concerns > 20:
            health_status = "POOR"
        elif recent_concerns > 10:
            health_status = "FAIR"

        return {
            "status": health_status,
            "recent_concerns": recent_concerns,
            "total_concerns": len(self.validation_log),
            "validations_enabled": self.validation_constraints["enable_validations"],
            "recommendations": [
                "Review validation settings if concerns are frequent" if recent_concerns > 0 else "System maintaining good validation practices"
            ]
        }

    def enable_validations(self, enable: bool = True) -> None:
        """
        Enable or disable validation checks.
        
        Args:
            enable: Whether to enable validations (default True)
        """
        self.validation_constraints["enable_validations"] = enable
        status = "enabled" if enable else "disabled"
        self.logger.info(f"Operation validations {status}")

    def set_blocking_mode(self, block: bool = False) -> None:
        """
        Set whether validation violations should block operations.
        
        Args:
            block: Whether to block on violations (default False for non-blocking)
        """
        self.validation_constraints["block_on_violations"] = block
        status = "blocking" if block else "non-blocking"
        self.logger.info(f"Operation validation mode set to {status}")