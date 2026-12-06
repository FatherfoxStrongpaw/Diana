"""
Diana_v2 Fail Safe System
Critical decision gating and safety mechanisms
"""

import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Callable
from enum import Enum
from dataclasses import dataclass
import threading

logger = logging.getLogger(__name__)

class SafetyLevel(Enum):
    """Safety levels for different operations"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
    EMERGENCY = "emergency"

class FailSafeAction(Enum):
    """Actions the fail safe system can take"""
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    BLOCK = "block"
    ESCALATE = "escalate"
    EMERGENCY_STOP = "emergency_stop"

@dataclass
class SafetyRule:
    """Individual safety rule"""
    id: str
    name: str
    description: str
    condition: Callable[[Dict[str, Any]], bool]
    action: FailSafeAction
    safety_level: SafetyLevel
    enabled: bool = True
    
class FailSafeSystem:
    """
    Fail Safe System for Diana_v2.
    
    Provides critical decision gating with:
    - Safety rule evaluation
    - Risk assessment
    - Emergency stop capabilities
    - User approval workflows
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.safety_rules: Dict[str, SafetyRule] = {}
        self.emergency_stop_active = False
        self.pending_approvals: Dict[str, Dict[str, Any]] = {}
        self.approval_timeout = self.config.get("approval_timeout", 300)  # 5 minutes
        self.lock = threading.Lock()
        
        # Initialize default safety rules
        self._init_default_rules()
        
        logger.info("Diana_v2 Fail Safe System initialized")
    
    def evaluate_safety(self, action: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate safety of an action.
        
        Args:
            action: Action being evaluated
            context: Context and parameters for the action
            
        Returns:
            Safety evaluation result
        """
        evaluation_start = time.time()
        
        result = {
            "action": action,
            "timestamp": datetime.now().isoformat(),
            "safety_decision": FailSafeAction.ALLOW,
            "safety_level": SafetyLevel.LOW,
            "triggered_rules": [],
            "risk_score": 0.0,
            "requires_approval": False,
            "emergency_stop": False,
            "evaluation_time_ms": 0.0,
            "warnings": [],
            "recommendations": []
        }
        
        try:
            # Check for emergency stop
            if self.emergency_stop_active:
                result["safety_decision"] = FailSafeAction.EMERGENCY_STOP
                result["emergency_stop"] = True
                result["warnings"].append("Emergency stop is active - all actions blocked")
                return result
            
            # Evaluate safety rules
            triggered_rules = []
            max_safety_level = SafetyLevel.LOW
            total_risk_score = 0.0
            
            with self.lock:
                for rule in self.safety_rules.values():
                    if not rule.enabled:
                        continue
                    
                    try:
                        if rule.condition(context):
                            triggered_rules.append({
                                "rule_id": rule.id,
                                "name": rule.name,
                                "description": rule.description,
                                "action": rule.action,
                                "safety_level": rule.safety_level
                            })
                            
                            # Update overall safety assessment
                            if self._safety_level_priority(rule.safety_level) > self._safety_level_priority(max_safety_level):
                                max_safety_level = rule.safety_level
                            
                            # Accumulate risk score
                            total_risk_score += self._get_risk_score(rule.safety_level)
                            
                    except Exception as e:
                        logger.error(f"Error evaluating safety rule {rule.id}: {e}")
                        result["warnings"].append(f"Safety rule evaluation failed: {rule.name}")
            
            # Determine overall safety decision
            result["triggered_rules"] = triggered_rules
            result["safety_level"] = max_safety_level
            result["risk_score"] = min(total_risk_score, 1.0)  # Cap at 1.0
            
            if triggered_rules:
                # Find the most restrictive action
                actions = [rule["action"] for rule in triggered_rules]
                result["safety_decision"] = self._get_most_restrictive_action(actions)
            
            # Set approval requirements
            if result["safety_decision"] in [FailSafeAction.REQUIRE_APPROVAL, FailSafeAction.ESCALATE]:
                result["requires_approval"] = True
            
            # Generate recommendations
            result["recommendations"] = self._generate_recommendations(result)
            
            result["evaluation_time_ms"] = (time.time() - evaluation_start) * 1000
            
            logger.debug(f"Safety evaluation for '{action}': {result['safety_decision'].value} (Risk: {result['risk_score']:.2f})")
            
        except Exception as e:
            logger.error(f"Error in safety evaluation: {e}")
            result["safety_decision"] = FailSafeAction.BLOCK
            result["warnings"].append(f"Safety evaluation failed: {str(e)}")
        
        return result
    
    def request_approval(self, action: str, context: Dict[str, Any], 
                        requester: str = "system") -> str:
        """
        Request approval for a safety-flagged action.
        
        Args:
            action: Action requiring approval
            context: Action context
            requester: Who/what is requesting approval
            
        Returns:
            Approval request ID
        """
        approval_id = f"approval_{int(time.time())}_{hash(action) % 10000}"
        
        with self.lock:
            self.pending_approvals[approval_id] = {
                "action": action,
                "context": context,
                "requester": requester,
                "requested_at": datetime.now().isoformat(),
                "expires_at": (datetime.now() + timedelta(seconds=self.approval_timeout)).isoformat(),
                "status": "pending"
            }
        
        logger.info(f"Approval requested for '{action}' by {requester} (ID: {approval_id})")
        return approval_id
    
    def approve_action(self, approval_id: str, approver: str) -> bool:
        """
        Approve a pending action.
        
        Args:
            approval_id: Approval request ID
            approver: Who is approving the action
            
        Returns:
            True if approved successfully
        """
        with self.lock:
            if approval_id not in self.pending_approvals:
                logger.warning(f"Approval ID {approval_id} not found")
                return False
            
            request = self.pending_approvals[approval_id]
            
            # Check if expired
            expires_at = datetime.fromisoformat(request["expires_at"])
            if datetime.now() > expires_at:
                request["status"] = "expired"
                logger.warning(f"Approval {approval_id} has expired")
                return False
            
            request["status"] = "approved"
            request["approved_by"] = approver
            request["approved_at"] = datetime.now().isoformat()
            
            logger.info(f"Action '{request['action']}' approved by {approver}")
            return True
    
    def deny_action(self, approval_id: str, denier: str, reason: str = "") -> bool:
        """
        Deny a pending action.
        
        Args:
            approval_id: Approval request ID
            denier: Who is denying the action
            reason: Reason for denial
            
        Returns:
            True if denied successfully
        """
        with self.lock:
            if approval_id not in self.pending_approvals:
                logger.warning(f"Approval ID {approval_id} not found")
                return False
            
            request = self.pending_approvals[approval_id]
            request["status"] = "denied"
            request["denied_by"] = denier
            request["denied_at"] = datetime.now().isoformat()
            request["denial_reason"] = reason
            
            logger.info(f"Action '{request['action']}' denied by {denier}: {reason}")
            return True
    
    def emergency_stop(self, reason: str, activator: str = "system") -> bool:
        """
        Activate emergency stop - blocks all actions.
        
        Args:
            reason: Reason for emergency stop
            activator: Who activated the emergency stop
            
        Returns:
            True if activated successfully
        """
        with self.lock:
            self.emergency_stop_active = True
            
            logger.critical(f"EMERGENCY STOP ACTIVATED by {activator}: {reason}")
            return True
    
    def clear_emergency_stop(self, clearer: str = "system") -> bool:
        """
        Clear emergency stop condition.
        
        Args:
            clearer: Who is clearing the emergency stop
            
        Returns:
            True if cleared successfully
        """
        with self.lock:
            self.emergency_stop_active = False
            
            logger.info(f"Emergency stop cleared by {clearer}")
            return True
    
    def add_safety_rule(self, rule: SafetyRule) -> bool:
        """
        Add a new safety rule.
        
        Args:
            rule: Safety rule to add
            
        Returns:
            True if added successfully
        """
        with self.lock:
            try:
                self.safety_rules[rule.id] = rule
                logger.info(f"Added safety rule: {rule.name}")
                return True
            except Exception as e:
                logger.error(f"Error adding safety rule: {e}")
                return False
    
    def get_pending_approvals(self) -> List[Dict[str, Any]]:
        """
        Get list of pending approval requests.
        
        Returns:
            List of pending approval requests
        """
        with self.lock:
            pending = []
            for approval_id, request in self.pending_approvals.items():
                if request["status"] == "pending":
                    # Check if expired
                    expires_at = datetime.fromisoformat(request["expires_at"])
                    if datetime.now() > expires_at:
                        request["status"] = "expired"
                    else:
                        request["approval_id"] = approval_id
                        pending.append(request.copy())
            
            return pending
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get fail safe system statistics.
        
        Returns:
            Dictionary of statistics
        """
        with self.lock:
            return {
                "emergency_stop_active": self.emergency_stop_active,
                "total_safety_rules": len(self.safety_rules),
                "enabled_safety_rules": len([r for r in self.safety_rules.values() if r.enabled]),
                "pending_approvals": len([r for r in self.pending_approvals.values() if r["status"] == "pending"]),
                "total_approval_requests": len(self.pending_approvals),
                "approval_timeout_seconds": self.approval_timeout
            }
    
    def _init_default_rules(self):
        """Initialize default safety rules"""
        # System modification rule
        self.safety_rules["system_modification"] = SafetyRule(
            id="system_modification",
            name="System Modification Protection",
            description="Requires approval for system configuration changes",
            condition=lambda ctx: ctx.get("action_type") in ["system_config", "file_system", "network_config"],
            action=FailSafeAction.REQUIRE_APPROVAL,
            safety_level=SafetyLevel.HIGH
        )
        
        # Data deletion rule
        self.safety_rules["data_deletion"] = SafetyRule(
            id="data_deletion",
            name="Data Deletion Protection",
            description="Blocks or requires approval for data deletion",
            condition=lambda ctx: "delete" in str(ctx.get("parameters", {})).lower(),
            action=FailSafeAction.REQUIRE_APPROVAL,
            safety_level=SafetyLevel.CRITICAL
        )
        
        # Emergency escalation rule
        self.safety_rules["emergency_escalation"] = SafetyRule(
            id="emergency_escalation",
            name="Emergency Escalation",
            description="Escalates emergency-priority actions",
            condition=lambda ctx: ctx.get("priority") == "emergency",
            action=FailSafeAction.ESCALATE,
            safety_level=SafetyLevel.EMERGENCY
        )
    
    def _safety_level_priority(self, level: SafetyLevel) -> int:
        """Get numeric priority for safety level"""
        priorities = {
            SafetyLevel.LOW: 1,
            SafetyLevel.MEDIUM: 2,
            SafetyLevel.HIGH: 3,
            SafetyLevel.CRITICAL: 4,
            SafetyLevel.EMERGENCY: 5
        }
        return priorities.get(level, 1)
    
    def _get_risk_score(self, level: SafetyLevel) -> float:
        """Get risk score for safety level"""
        scores = {
            SafetyLevel.LOW: 0.1,
            SafetyLevel.MEDIUM: 0.3,
            SafetyLevel.HIGH: 0.6,
            SafetyLevel.CRITICAL: 0.8,
            SafetyLevel.EMERGENCY: 1.0
        }
        return scores.get(level, 0.1)
    
    def _get_most_restrictive_action(self, actions: List[FailSafeAction]) -> FailSafeAction:
        """Get the most restrictive action from a list"""
        priority_order = [
            FailSafeAction.EMERGENCY_STOP,
            FailSafeAction.BLOCK,
            FailSafeAction.ESCALATE,
            FailSafeAction.REQUIRE_APPROVAL,
            FailSafeAction.ALLOW
        ]
        
        for action in priority_order:
            if action in actions:
                return action
        
        return FailSafeAction.ALLOW
    
    def _generate_recommendations(self, evaluation: Dict[str, Any]) -> List[str]:
        """Generate safety recommendations based on evaluation"""
        recommendations = []
        
        if evaluation["risk_score"] > 0.7:
            recommendations.append("High risk action - consider alternative approaches")
        
        if evaluation["safety_decision"] == FailSafeAction.REQUIRE_APPROVAL:
            recommendations.append("User approval required before proceeding")
        
        if evaluation["safety_decision"] == FailSafeAction.BLOCK:
            recommendations.append("Action blocked by safety rules - review and modify parameters")
        
        if len(evaluation["triggered_rules"]) > 1:
            recommendations.append("Multiple safety rules triggered - review action carefully")
        
        return recommendations