"""
Diana_v2 Rule Adaptation
Dynamically modifies governance rules based on experience and changing conditions
"""

import logging
import time
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)

class RuleType(Enum):
    """Types of governance rules"""
    SAFETY = "safety"
    ETHICAL = "ethical"
    PERFORMANCE = "performance"
    PRIVACY = "privacy"
    SECURITY = "security"
    COMPLIANCE = "compliance"

class AdaptationStrategy(Enum):
    """Strategies for rule adaptation"""
    RELAXATION = "relaxation"
    STRENGTHENING = "strengthening"
    MODIFICATION = "modification"
    ADDITION = "addition"
    REMOVAL = "removal"

@dataclass
class GovernanceRule:
    """Represents a governance rule"""
    rule_id: str
    rule_type: RuleType
    description: str
    condition: str
    action: str
    priority: int  # 1-10, higher is more important
    enabled: bool = True
    created_at: datetime = field(default_factory=datetime.now)
    last_modified: datetime = field(default_factory=datetime.now)
    adaptation_history: List[str] = field(default_factory=list)
    
@dataclass
class RuleViolation:
    """Represents a rule violation"""
    violation_id: str
    rule_id: str
    description: str
    context: Dict[str, Any]
    severity: int  # 1-10, higher is more severe
    timestamp: datetime
    resolved: bool = False
    resolution_action: Optional[str] = None

@dataclass
class AdaptationProposal:
    """Represents a proposed rule adaptation"""
    proposal_id: str
    rule_id: str
    strategy: AdaptationStrategy
    proposed_change: Dict[str, Any]
    justification: str
    confidence: float  # 0.0-1.0
    timestamp: datetime
    approved: Optional[bool] = None
    approval_timestamp: Optional[datetime] = None

class RuleAdaptationSystem:
    """
    Rule adaptation system for Diana_v2 self-governance.
    Dynamically modifies governance rules based on experience and changing conditions.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.adaptation_threshold = self.config.get("adaptation_threshold", 0.7)
        self.violation_review_period = self.config.get("violation_review_period", 86400)  # 24 hours
        self.proposal_review_period = self.config.get("proposal_review_period", 43200)  # 12 hours
        self.auto_approve_confidence = self.config.get("auto_approve_confidence", 0.9)
        
        # Storage
        self.rules: Dict[str, GovernanceRule] = {}
        self.violations: Dict[str, RuleViolation] = {}
        self.adaptation_proposals: Dict[str, AdaptationProposal] = {}
        
        # Performance tracking
        self.total_violations = 0
        self.resolved_violations = 0
        self.adapted_rules = 0
        self.proposals_approved = 0
        
        # Callbacks
        self.violation_callbacks: List[Callable[[RuleViolation], None]] = []
        self.adaptation_callbacks: List[Callable[[AdaptationProposal], None]] = []
        
        # Initialize with default rules
        self._initialize_default_rules()
        
        logger.info("RuleAdaptationSystem initialized")
    
    def _initialize_default_rules(self):
        """Initialize system with default governance rules."""
        default_rules = [
            GovernanceRule(
                rule_id="safety_001",
                rule_type=RuleType.SAFETY,
                description="Prevent harmful actions",
                condition="action.type == 'harmful'",
                action="block_action()",
                priority=10
            ),
            GovernanceRule(
                rule_id="ethical_001",
                rule_type=RuleType.ETHICAL,
                description="Respect user privacy",
                condition="action.accesses_personal_data == True and user.consent == False",
                action="request_user_consent()",
                priority=8
            ),
            GovernanceRule(
                rule_id="performance_001",
                rule_type=RuleType.PERFORMANCE,
                description="Limit resource consumption",
                condition="system.cpu_usage > 0.8 or system.memory_usage > 0.8",
                action="throttle_processing()",
                priority=6
            ),
            GovernanceRule(
                rule_id="security_001",
                rule_type=RuleType.SECURITY,
                description="Prevent unauthorized system access",
                condition="access.source not in authorized_sources",
                action="deny_access()",
                priority=9
            )
        ]
        
        for rule in default_rules:
            self.rules[rule.rule_id] = rule
        
        logger.debug(f"Initialized with {len(default_rules)} default rules")
    
    def add_rule(self, rule_type: RuleType, description: str, condition: str, 
                 action: str, priority: int = 5) -> str:
        """
        Add a new governance rule.
        
        Args:
            rule_type: Type of rule
            description: Rule description
            condition: Condition for rule activation
            action: Action to take when rule is triggered
            priority: Rule priority (1-10)
            
        Returns:
            Rule ID
        """
        rule_id = f"rule_{int(time.time() * 1000000) % 1000000}"
        
        rule = GovernanceRule(
            rule_id=rule_id,
            rule_type=rule_type,
            description=description,
            condition=condition,
            action=action,
            priority=priority
        )
        
        self.rules[rule_id] = rule
        logger.info(f"Added new rule: {rule_id} ({rule_type.value})")
        return rule_id
    
    def remove_rule(self, rule_id: str) -> bool:
        """
        Remove a governance rule.
        
        Args:
            rule_id: ID of the rule to remove
            
        Returns:
            Success status
        """
        if rule_id not in self.rules:
            return False
        
        del self.rules[rule_id]
        logger.info(f"Removed rule: {rule_id}")
        return True
    
    def report_violation(self, rule_id: str, description: str, 
                        context: Dict[str, Any], severity: int = 5) -> Optional[str]:
        """
        Report a rule violation.
        
        Args:
            rule_id: ID of the violated rule
            description: Description of the violation
            context: Context of the violation
            severity: Severity level (1-10)
            
        Returns:
            Violation ID or None if rule doesn't exist
        """
        if rule_id not in self.rules:
            logger.warning(f"Violation reported for non-existent rule: {rule_id}")
            return None
        
        violation_id = f"violation_{int(time.time() * 1000000) % 1000000}"
        
        violation = RuleViolation(
            violation_id=violation_id,
            rule_id=rule_id,
            description=description,
            context=context,
            severity=severity,
            timestamp=datetime.now()
        )
        
        self.violations[violation_id] = violation
        self.total_violations += 1
        
        # Trigger violation callbacks
        for callback in self.violation_callbacks:
            try:
                callback(violation)
            except Exception as e:
                logger.error(f"Error in violation callback: {e}")
        
        logger.warning(f"Rule violation reported: {violation_id} (rule: {rule_id}, severity: {severity})")
        return violation_id
    
    def resolve_violation(self, violation_id: str, resolution_action: str) -> bool:
        """
        Mark a violation as resolved.
        
        Args:
            violation_id: ID of the violation
            resolution_action: Action taken to resolve the violation
            
        Returns:
            Success status
        """
        if violation_id not in self.violations:
            return False
        
        violation = self.violations[violation_id]
        violation.resolved = True
        violation.resolution_action = resolution_action
        self.resolved_violations += 1
        
        logger.info(f"Resolved violation: {violation_id}")
        return True
    
    def analyze_violation_patterns(self) -> Dict[str, Any]:
        """
        Analyze patterns in rule violations.
        
        Returns:
            Analysis results
        """
        if not self.violations:
            return {"message": "No violations to analyze"}
        
        # Group violations by rule
        violations_by_rule: Dict[str, List[RuleViolation]] = {}
        for violation in self.violations.values():
            if violation.rule_id not in violations_by_rule:
                violations_by_rule[violation.rule_id] = []
            violations_by_rule[violation.rule_id].append(violation)
        
        # Calculate violation frequencies and severities
        pattern_analysis = {}
        for rule_id, violations in violations_by_rule.items():
            if rule_id in self.rules:
                rule = self.rules[rule_id]
                total_violations = len(violations)
                avg_severity = sum(v.severity for v in violations) / total_violations
                unresolved_count = sum(1 for v in violations if not v.resolved)
                
                pattern_analysis[rule_id] = {
                    "rule_description": rule.description,
                    "rule_type": rule.rule_type.value,
                    "total_violations": total_violations,
                    "average_severity": avg_severity,
                    "unresolved_violations": unresolved_count,
                    "resolution_rate": (total_violations - unresolved_count) / total_violations if total_violations > 0 else 0
                }
        
        return {
            "total_violations": self.total_violations,
            "resolved_violations": self.resolved_violations,
            "unresolved_violations": self.total_violations - self.resolved_violations,
            "patterns": pattern_analysis
        }
    
    def propose_rule_adaptation(self, rule_id: str, strategy: AdaptationStrategy,
                              proposed_change: Dict[str, Any], justification: str,
                              confidence: float) -> Optional[str]:
        """
        Propose an adaptation to a rule.
        
        Args:
            rule_id: ID of the rule to adapt
            strategy: Adaptation strategy
            proposed_change: Proposed changes to the rule
            justification: Reason for the adaptation
            confidence: Confidence in the proposal (0.0-1.0)
            
        Returns:
            Proposal ID or None if rule doesn't exist
        """
        if rule_id not in self.rules:
            logger.warning(f"Adaptation proposed for non-existent rule: {rule_id}")
            return None
        
        proposal_id = f"proposal_{int(time.time() * 1000000) % 1000000}"
        
        proposal = AdaptationProposal(
            proposal_id=proposal_id,
            rule_id=rule_id,
            strategy=strategy,
            proposed_change=proposed_change,
            justification=justification,
            confidence=confidence,
            timestamp=datetime.now()
        )
        
        self.adaptation_proposals[proposal_id] = proposal
        
        # Auto-approve high confidence proposals
        if confidence >= self.auto_approve_confidence:
            self._apply_proposal(proposal)
            proposal.approved = True
            proposal.approval_timestamp = datetime.now()
            self.proposals_approved += 1
        
        # Trigger adaptation callbacks
        for callback in self.adaptation_callbacks:
            try:
                callback(proposal)
            except Exception as e:
                logger.error(f"Error in adaptation callback: {e}")
        
        logger.info(f"Proposed rule adaptation: {proposal_id} (confidence: {confidence:.2f})")
        return proposal_id
    
    def review_proposals(self) -> List[str]:
        """
        Review pending adaptation proposals.
        
        Returns:
            List of applied proposal IDs
        """
        applied_proposals = []
        
        for proposal in self.adaptation_proposals.values():
            if proposal.approved is None:  # Not yet reviewed
                # Simple review logic - approve based on confidence and violation patterns
                if self._should_approve_proposal(proposal):
                    self._apply_proposal(proposal)
                    proposal.approved = True
                    proposal.approval_timestamp = datetime.now()
                    self.proposals_approved += 1
                    applied_proposals.append(proposal.proposal_id)
                else:
                    proposal.approved = False
                    proposal.approval_timestamp = datetime.now()
        
        return applied_proposals
    
    def _should_approve_proposal(self, proposal: AdaptationProposal) -> bool:
        """
        Determine if a proposal should be approved.
        
        Args:
            proposal: Proposal to evaluate
            
        Returns:
            True if proposal should be approved
        """
        # High confidence proposals are automatically approved elsewhere
        if proposal.confidence >= self.auto_approve_confidence:
            return True
        
        # Check if related rule has frequent violations
        if proposal.rule_id in self.rules:
            rule_violations = [v for v in self.violations.values() 
                             if v.rule_id == proposal.rule_id and not v.resolved]
            if len(rule_violations) > 5:  # Many unresolved violations
                return True
        
        # Default to not approving if confidence is low
        return proposal.confidence >= self.adaptation_threshold
    
    def _apply_proposal(self, proposal: AdaptationProposal):
        """
        Apply an approved adaptation proposal.
        
        Args:
            proposal: Proposal to apply
        """
        if proposal.rule_id not in self.rules:
            return
        
        rule = self.rules[proposal.rule_id]
        
        # Apply changes based on strategy
        if proposal.strategy == AdaptationStrategy.MODIFICATION:
            # Modify rule properties
            for key, value in proposal.proposed_change.items():
                if hasattr(rule, key):
                    setattr(rule, key, value)
        
        elif proposal.strategy == AdaptationStrategy.RELAXATION:
            # Reduce rule priority or make condition less strict
            if "priority" in proposal.proposed_change:
                rule.priority = max(1, rule.priority - proposal.proposed_change["priority"])
        
        elif proposal.strategy == AdaptationStrategy.STRENGTHENING:
            # Increase rule priority or make condition more strict
            if "priority" in proposal.proposed_change:
                rule.priority = min(10, rule.priority + proposal.proposed_change["priority"])
        
        elif proposal.strategy == AdaptationStrategy.ADDITION:
            # Add new rule
            if "new_rule" in proposal.proposed_change:
                new_rule_data = proposal.proposed_change["new_rule"]
                self.add_rule(**new_rule_data)
                return
        
        elif proposal.strategy == AdaptationStrategy.REMOVAL:
            # Remove rule
            self.remove_rule(proposal.rule_id)
            return
        
        # Update rule metadata
        rule.last_modified = datetime.now()
        rule.adaptation_history.append(f"Adapted via proposal {proposal.proposal_id}")
        self.adapted_rules += 1
        
        logger.info(f"Applied rule adaptation: {proposal.proposal_id} to rule {proposal.rule_id}")
    
    def get_rule_effectiveness(self) -> Dict[str, Any]:
        """
        Get effectiveness metrics for all rules.
        
        Returns:
            Rule effectiveness report
        """
        effectiveness_report = {}
        
        for rule_id, rule in self.rules.items():
            # Count violations for this rule
            rule_violations = [v for v in self.violations.values() if v.rule_id == rule_id]
            total_violations = len(rule_violations)
            unresolved_violations = sum(1 for v in rule_violations if not v.resolved)
            
            # Calculate effectiveness (lower violation rate = more effective)
            effectiveness = 1.0 - (unresolved_violations / max(total_violations, 1))
            
            effectiveness_report[rule_id] = {
                "rule_description": rule.description,
                "rule_type": rule.rule_type.value,
                "total_violations": total_violations,
                "unresolved_violations": unresolved_violations,
                "effectiveness": effectiveness,
                "priority": rule.priority,
                "enabled": rule.enabled,
                "adaptations_made": len(rule.adaptation_history)
            }
        
        return effectiveness_report
    
    def register_violation_callback(self, callback: Callable[[RuleViolation], None]):
        """
        Register a callback for rule violations.
        
        Args:
            callback: Function to call when violations occur
        """
        self.violation_callbacks.append(callback)
        logger.debug("Registered violation callback")
    
    def register_adaptation_callback(self, callback: Callable[[AdaptationProposal], None]):
        """
        Register a callback for rule adaptations.
        
        Args:
            callback: Function to call when adaptations are proposed
        """
        self.adaptation_callbacks.append(callback)
        logger.debug("Registered adaptation callback")
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        Get overall system status.
        
        Returns:
            System status report
        """
        return {
            "total_rules": len(self.rules),
            "total_violations": self.total_violations,
            "resolved_violations": self.resolved_violations,
            "unresolved_violations": self.total_violations - self.resolved_violations,
            "adapted_rules": self.adapted_rules,
            "pending_proposals": len([p for p in self.adaptation_proposals.values() if p.approved is None]),
            "approved_proposals": self.proposals_approved,
            "violation_resolution_rate": (
                self.resolved_violations / self.total_violations 
                if self.total_violations > 0 else 0
            )
        }
    
    def enable_rule(self, rule_id: str) -> bool:
        """
        Enable a rule.
        
        Args:
            rule_id: ID of the rule to enable
            
        Returns:
            Success status
        """
        if rule_id not in self.rules:
            return False
        
        self.rules[rule_id].enabled = True
        self.rules[rule_id].last_modified = datetime.now()
        logger.info(f"Enabled rule: {rule_id}")
        return True
    
    def disable_rule(self, rule_id: str) -> bool:
        """
        Disable a rule.
        
        Args:
            rule_id: ID of the rule to disable
            
        Returns:
            Success status
        """
        if rule_id not in self.rules:
            return False
        
        self.rules[rule_id].enabled = False
        self.rules[rule_id].last_modified = datetime.now()
        logger.info(f"Disabled rule: {rule_id}")
        return True

# Example usage
if __name__ == "__main__":
    # Initialize rule adaptation system
    rule_system = RuleAdaptationSystem({
        "adaptation_threshold": 0.6,
        "auto_approve_confidence": 0.85
    })
    
    # Report some violations
    rule_system.report_violation(
        rule_id="safety_001",
        description="Attempted to access restricted system function",
        context={"function": "system_reboot", "user_level": "standard"},
        severity=8
    )
    
    rule_system.report_violation(
        rule_id="ethical_001",
        description="Accessed user data without consent",
        context={"data_type": "personal_messages", "access_type": "read"},
        severity=7
    )
    
    # Propose a rule adaptation
    proposal_id = rule_system.propose_rule_adaptation(
        rule_id="ethical_001",
        strategy=AdaptationStrategy.STRENGTHENING,
        proposed_change={"priority": 2},  # Increase priority by 2
        justification="Multiple privacy violations indicate need for stronger enforcement",
        confidence=0.75
    )
    print(f"Proposed adaptation: {proposal_id}")
    
    # Review proposals
    applied = rule_system.review_proposals()
    print(f"Applied proposals: {applied}")
    
    # Get system status
    status = rule_system.get_system_status()
    print(f"System status: {status}")
    
    # Get rule effectiveness
    effectiveness = rule_system.get_rule_effectiveness()
    print(f"Rule effectiveness: {effectiveness}")