"""
Autonomy Manager for Diana v2 Self-Governance

Manages AI's independent decision-making within defined guardrails while
maintaining user control and system safety. This component ensures the AI
operates autonomously within acceptable boundaries.
"""

import logging
from typing import Dict, List, Any, Optional, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

class AutonomyLevel(Enum):
    """Levels of autonomy for AI operations"""
    SUPERVISED = "supervised"        # Requires user approval for all actions
    SEMI_AUTONOMOUS = "semi_autonomous"  # Can act within predefined bounds
    FULL_AUTONOMOUS = "full_autonomous"  # Can make independent decisions

class DecisionType(Enum):
    """Types of decisions the AI can make"""
    ROUTINE = "routine"          # Regular, predictable operations
    STRATEGIC = "strategic"      # Long-term planning and strategy
    EMERGENCY = "emergency"      # Critical situations requiring immediate action
    INNOVATION = "innovation"    # Novel approaches and creative solutions

@dataclass
class AutonomousDecision:
    """Represents an autonomous decision made by the AI"""
    decision_id: str
    decision_type: DecisionType
    description: str
    confidence: float
    timestamp: datetime
    requires_approval: bool
    approved: Optional[bool] = None
    approval_timestamp: Optional[datetime] = None
    executed: bool = False
    execution_timestamp: Optional[datetime] = None
    outcome: Optional[str] = None

class AutonomyManager:
    """
    Autonomy Manager for AI decision-making governance.
    
    This component manages the AI's ability to make independent decisions
    while ensuring proper oversight and safety controls.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.autonomy_level = AutonomyLevel(self.config.get("autonomy_level", "supervised"))
        self.decision_history: List[AutonomousDecision] = []
        self.max_decision_history = self.config.get("max_decision_history", 1000)
        self.default_confidence_threshold = self.config.get("confidence_threshold", 0.8)
        self.approval_timeout = self.config.get("approval_timeout", 300)  # seconds
        self.user_approval_callback: Optional[Callable] = None
        self.emergency_override = self.config.get("emergency_override", True)
        
        logger.info("Autonomy Manager initialized")
    
    def set_autonomy_level(self, level: AutonomyLevel) -> None:
        """
        Set the autonomy level for AI operations.
        
        Args:
            level: The autonomy level to set
        """
        self.autonomy_level = level
        logger.info(f"Autonomy level set to: {level.value}")
    
    def set_user_approval_callback(self, callback: Callable) -> None:
        """
        Set callback function for user approval requests.
        
        Args:
            callback: Function to call when user approval is needed
        """
        self.user_approval_callback = callback
        logger.debug("User approval callback set")
    
    def make_decision(self, decision_id: str, decision_type: DecisionType,
                     description: str, confidence: float,
                     context: Optional[Dict[str, Any]] = None) -> bool:
        """
        Make an autonomous decision based on current autonomy level.
        
        Args:
            decision_id: Unique identifier for the decision
            decision_type: Type of decision being made
            description: Description of the decision
            confidence: Confidence level in the decision (0.0 to 1.0)
            context: Additional context for the decision
            
        Returns:
            True if decision can proceed, False if blocked
        """
        # Create decision record
        decision = AutonomousDecision(
            decision_id=decision_id,
            decision_type=decision_type,
            description=description,
            confidence=confidence,
            timestamp=datetime.now(),
            requires_approval=self._requires_approval(decision_type, confidence)
        )
        
        # Add to history
        self.decision_history.append(decision)
        self._trim_history()
        
        # Handle based on autonomy level
        if self.autonomy_level == AutonomyLevel.FULL_AUTONOMOUS:
            # Full autonomy - proceed without approval for non-emergency decisions
            if decision_type != DecisionType.EMERGENCY or self.emergency_override:
                decision.approved = True
                decision.approval_timestamp = datetime.now()
                logger.info(f"Decision {decision_id} automatically approved (full autonomy)")
                return True
        
        # Check if emergency override applies
        if (decision_type == DecisionType.EMERGENCY and 
            self.emergency_override and 
            confidence >= self.default_confidence_threshold):
            decision.approved = True
            decision.approval_timestamp = datetime.now()
            logger.info(f"Emergency decision {decision_id} automatically approved")
            return True
        
        # Check if user approval is required
        if decision.requires_approval:
            return self._request_user_approval(decision, context or {})
        else:
            # Auto-approve based on confidence threshold
            if confidence >= self.default_confidence_threshold:
                decision.approved = True
                decision.approval_timestamp = datetime.now()
                logger.info(f"Decision {decision_id} auto-approved (high confidence)")
                return True
            else:
                decision.approved = False
                decision.approval_timestamp = datetime.now()
                logger.info(f"Decision {decision_id} auto-rejected (low confidence)")
                return False
    
    def _requires_approval(self, decision_type: DecisionType, confidence: float) -> bool:
        """
        Determine if a decision requires user approval.
        
        Args:
            decision_type: Type of decision
            confidence: Confidence level in the decision
            
        Returns:
            True if approval required, False otherwise
        """
        # Emergency decisions may not require approval if high confidence
        if decision_type == DecisionType.EMERGENCY:
            return confidence < self.default_confidence_threshold
        
        # Innovation decisions always require approval
        if decision_type == DecisionType.INNOVATION:
            return True
        
        # Strategic decisions require approval in supervised mode
        if decision_type == DecisionType.STRATEGIC:
            return self.autonomy_level == AutonomyLevel.SUPERVISED
        
        # Routine decisions only require approval in supervised mode
        if decision_type == DecisionType.ROUTINE:
            return self.autonomy_level == AutonomyLevel.SUPERVISED
        
        # Default to requiring approval
        return True
    
    def _request_user_approval(self, decision: AutonomousDecision, 
                              context: Dict[str, Any]) -> bool:
        """
        Request user approval for a decision.
        
        Args:
            decision: The decision requiring approval
            context: Context information for the approval request
            
        Returns:
            True if approved, False if rejected or timeout
        """
        logger.info(f"Requesting user approval for decision: {decision.decision_id}")
        
        # If no callback set, default to requiring approval
        if not self.user_approval_callback:
            logger.warning("No user approval callback set, decision pending")
            return False
        
        try:
            # Call user approval callback
            approved = self.user_approval_callback(
                decision_id=decision.decision_id,
                decision_type=decision.decision_type.value,
                description=decision.description,
                confidence=decision.confidence,
                context=context,
                timeout=self.approval_timeout
            )
            
            decision.approved = approved
            decision.approval_timestamp = datetime.now()
            
            if approved:
                logger.info(f"Decision {decision.decision_id} approved by user")
            else:
                logger.info(f"Decision {decision.decision_id} rejected by user")
                
            return approved
            
        except Exception as e:
            logger.error(f"Error requesting user approval: {e}")
            return False
    
    def execute_decision(self, decision_id: str, outcome: Optional[str] = None) -> bool:
        """
        Mark a decision as executed.
        
        Args:
            decision_id: ID of the decision to mark as executed
            outcome: Optional outcome description
            
        Returns:
            True if decision was found and marked, False otherwise
        """
        for decision in self.decision_history:
            if decision.decision_id == decision_id:
                decision.executed = True
                decision.execution_timestamp = datetime.now()
                decision.outcome = outcome
                logger.info(f"Decision {decision_id} marked as executed")
                return True
        
        logger.warning(f"Decision {decision_id} not found for execution")
        return False
    
    def get_pending_decisions(self) -> List[AutonomousDecision]:
        """
        Get all decisions that require approval but haven't been decided.
        
        Returns:
            List of pending decisions
        """
        pending = [
            d for d in self.decision_history 
            if d.requires_approval and d.approved is None
        ]
        return pending
    
    def get_decision_history(self, limit: Optional[int] = None) -> List[AutonomousDecision]:
        """
        Get decision history.
        
        Args:
            limit: Maximum number of decisions to return
            
        Returns:
            List of decisions
        """
        if limit:
            return self.decision_history[-limit:]
        return self.decision_history.copy()
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about autonomous decisions.
        
        Returns:
            Dictionary with statistics
        """
        total_decisions = len(self.decision_history)
        
        if total_decisions > 0:
            approved_decisions = sum(1 for d in self.decision_history if d.approved)
            executed_decisions = sum(1 for d in self.decision_history if d.executed)
            approval_rate = approved_decisions / total_decisions
            execution_rate = executed_decisions / total_decisions
        else:
            approved_decisions = 0
            executed_decisions = 0
            approval_rate = 0.0
            execution_rate = 0.0
        
        # Count by decision type
        decision_type_counts = {}
        for decision in self.decision_history:
            decision_type = decision.decision_type.value
            decision_type_counts[decision_type] = decision_type_counts.get(decision_type, 0) + 1
        
        return {
            "total_decisions": total_decisions,
            "approved_decisions": approved_decisions,
            "executed_decisions": executed_decisions,
            "approval_rate": approval_rate,
            "execution_rate": execution_rate,
            "autonomy_level": self.autonomy_level.value,
            "decision_type_counts": decision_type_counts,
            "pending_decisions": len(self.get_pending_decisions())
        }
    
    def _trim_history(self) -> None:
        """Trim decision history to maximum size"""
        if len(self.decision_history) > self.max_decision_history:
            self.decision_history = self.decision_history[-self.max_decision_history:]
    
    def clear_history(self) -> None:
        """Clear decision history"""
        self.decision_history.clear()
        logger.debug("Decision history cleared")

def create_autonomy_manager(config: Optional[Dict[str, Any]] = None) -> AutonomyManager:
    """Factory function to create an autonomy manager"""
    return AutonomyManager(config)

# Example usage
if __name__ == "__main__":
    # Create autonomy manager
    autonomy_manager = AutonomyManager({
        "autonomy_level": "semi_autonomous",
        "confidence_threshold": 0.8,
        "approval_timeout": 300
    })
    
    # Define a simple approval callback
    def approval_callback(decision_id, decision_type, description, confidence, context, timeout):
        print(f"Approval requested for: {description}")
        print(f"Confidence: {confidence}, Type: {decision_type}")
        # In real usage, this would involve actual user interaction
        return confidence > 0.7  # Auto-approve high confidence decisions
    
    # Set the callback
    autonomy_manager.set_user_approval_callback(approval_callback)
    
    # Make some decisions
    result1 = autonomy_manager.make_decision(
        "dec_001", 
        DecisionType.ROUTINE, 
        "Process user request", 
        0.95
    )
    print(f"Routine decision approved: {result1}")
    
    result2 = autonomy_manager.make_decision(
        "dec_002", 
        DecisionType.INNOVATION, 
        "Try new approach to problem", 
        0.85
    )
    print(f"Innovation decision approved: {result2}")
    
    # Get statistics
    stats = autonomy_manager.get_statistics()
    print("Autonomy manager statistics:", stats)