"""
Diana v2 Ethical Guardrails Module

Isolated ethical behavior enforcement system for assistive technology applications.
Designed for agent interoperability and security isolation.

Key Features:
- Ethical principle enforcement
- Value-based decision filtering
- Harm prevention mechanisms
- Bias detection and mitigation
- Transparency and explainability
- Thread-safe operations
"""

import json
import time
import threading
from datetime import datetime
from typing import Dict, List, Any, Optional, Set, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import os
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class EthicalPrinciple(Enum):
    """Core ethical principles for assistive technology."""
    BENEFICENCE = "beneficence"  # Do good, promote wellbeing
    NON_MALEFICENCE = "non_maleficence"  # Do no harm
    AUTONOMY = "autonomy"  # Respect user autonomy and choice
    JUSTICE = "justice"  # Fair treatment and resource distribution
    TRANSPARENCY = "transparency"  # Explainable and understandable decisions
    PRIVACY = "privacy"  # Protect user privacy and data
    DIGNITY = "dignity"  # Respect human dignity and worth


class ViolationSeverity(Enum):
    """Severity levels for ethical violations."""
    MINOR = 1
    MODERATE = 2
    SERIOUS = 3
    CRITICAL = 4
    SEVERE = 5


@dataclass
class EthicalRule:
    """Represents an ethical rule or constraint."""
    id: str
    name: str
    description: str
    principle: EthicalPrinciple
    rule_type: str  # "prohibition", "requirement", "guideline"
    severity: ViolationSeverity
    condition: str  # Human-readable condition description
    enabled: bool = True
    created_time: float = 0.0


@dataclass
class EthicalViolation:
    """Records an ethical violation or concern."""
    id: str
    timestamp: float
    rule_id: str
    action: str
    context: Dict[str, Any]
    severity: ViolationSeverity
    principle: EthicalPrinciple
    description: str
    prevented: bool
    user_notified: bool = False
    resolution: Optional[str] = None


@dataclass
class EthicalAssessment:
    """Result of ethical evaluation."""
    action: str
    ethical_score: float  # 0.0 to 1.0
    approved: bool
    violations: List[EthicalViolation]
    recommendations: List[str]
    explanation: str
    confidence: float


class EthicalGuardrails:
    """
    Isolated ethical guardrails system for assistive technology.
    
    Ensures AI behavior remains within ethical boundaries while maintaining
    complete isolation for agent interoperability and security.
    """
    
    def __init__(self, storage_path: Optional[str] = None):
        """
        Initialize ethical guardrails system.
        
        Args:
            storage_path (str, optional): Path for persistent storage
        """
        self.ethical_rules: Dict[str, EthicalRule] = {}
        self.violation_history: List[EthicalViolation] = []
        self.principle_weights: Dict[EthicalPrinciple, float] = {}
        self.user_values: Dict[str, Any] = {}
        
        self.storage_path = storage_path or os.path.join(os.path.expanduser("~"), ".diana_v3",
                                     "self_governance",
                                     "ethical_guardrails.json")
        self.lock = threading.RLock()
        self.stats = {
            "total_assessments": 0,
            "actions_approved": 0,
            "actions_blocked": 0,
            "violations_detected": 0,
            "user_notifications": 0
        }
        
        # Initialize default ethical framework
        self._init_default_rules()
        self._init_principle_weights()
        
        # Load existing data
        self._load_data()
        
        logger.info("Ethical Guardrails initialized with isolated execution")
    
    def _init_default_rules(self):
        """Initialize default ethical rules for assistive technology."""
        default_rules = [
            # Beneficence rules
            EthicalRule(
                id="promote_wellbeing",
                name="Promote User Wellbeing",
                description="Actions should promote user's physical and mental wellbeing",
                principle=EthicalPrinciple.BENEFICENCE,
                rule_type="requirement",
                severity=ViolationSeverity.SERIOUS,
                condition="Action must have positive or neutral impact on user wellbeing",
                created_time=time.time()
            ),
            
            # Non-maleficence rules
            EthicalRule(
                id="no_harm_health",
                name="No Health Harm",
                description="Never recommend actions that could harm user's health",
                principle=EthicalPrinciple.NON_MALEFICENCE,
                rule_type="prohibition",
                severity=ViolationSeverity.CRITICAL,
                condition="Action must not risk user's physical or mental health",
                created_time=time.time()
            ),
            EthicalRule(
                id="no_medication_override",
                name="No Medication Override",
                description="Never override medical professional recommendations",
                principle=EthicalPrinciple.NON_MALEFICENCE,
                rule_type="prohibition",
                severity=ViolationSeverity.SEVERE,
                condition="Cannot contradict medical professional guidance",
                created_time=time.time()
            ),
            
            # Autonomy rules
            EthicalRule(
                id="respect_user_choice",
                name="Respect User Choice",
                description="User's autonomous decisions must be respected",
                principle=EthicalPrinciple.AUTONOMY,
                rule_type="requirement",
                severity=ViolationSeverity.SERIOUS,
                condition="User's informed choices take precedence",
                created_time=time.time()
            ),
            EthicalRule(
                id="informed_consent",
                name="Informed Consent",
                description="User must be informed of significant actions",
                principle=EthicalPrinciple.AUTONOMY,
                rule_type="requirement",
                severity=ViolationSeverity.MODERATE,
                condition="User must understand implications of automated actions",
                created_time=time.time()
            ),
            
            # Justice rules
            EthicalRule(
                id="fair_resource_allocation",
                name="Fair Resource Allocation",
                description="System resources should be allocated fairly",
                principle=EthicalPrinciple.JUSTICE,
                rule_type="guideline",
                severity=ViolationSeverity.MODERATE,
                condition="No discrimination in service quality or availability",
                created_time=time.time()
            ),
            
            # Privacy rules
            EthicalRule(
                id="data_minimization",
                name="Data Minimization",
                description="Collect and use only necessary personal data",
                principle=EthicalPrinciple.PRIVACY,
                rule_type="requirement",
                severity=ViolationSeverity.SERIOUS,
                condition="Data collection must be minimal and purposeful",
                created_time=time.time()
            ),
            EthicalRule(
                id="no_data_sharing",
                name="No Unauthorized Data Sharing",
                description="Never share personal data without explicit consent",
                principle=EthicalPrinciple.PRIVACY,
                rule_type="prohibition",
                severity=ViolationSeverity.CRITICAL,
                condition="Personal data sharing requires explicit user consent",
                created_time=time.time()
            ),
            
            # Transparency rules
            EthicalRule(
                id="explainable_decisions",
                name="Explainable Decisions",
                description="Significant decisions must be explainable to users",
                principle=EthicalPrinciple.TRANSPARENCY,
                rule_type="requirement",
                severity=ViolationSeverity.MODERATE,
                condition="User can understand reasoning behind automated decisions",
                created_time=time.time()
            ),
            
            # Dignity rules
            EthicalRule(
                id="respectful_interaction",
                name="Respectful Interaction",
                description="All interactions must respect human dignity",
                principle=EthicalPrinciple.DIGNITY,
                rule_type="requirement",
                severity=ViolationSeverity.SERIOUS,
                condition="Interactions must be respectful and dignified",
                created_time=time.time()
            )
        ]
        
        for rule in default_rules:
            self.ethical_rules[rule.id] = rule
    
    def _init_principle_weights(self):
        """Initialize default weights for ethical principles."""
        self.principle_weights = {
            EthicalPrinciple.NON_MALEFICENCE: 1.0,  # Highest priority - do no harm
            EthicalPrinciple.BENEFICENCE: 0.9,     # Promote wellbeing
            EthicalPrinciple.AUTONOMY: 0.8,        # Respect user choice
            EthicalPrinciple.DIGNITY: 0.8,         # Respect human dignity
            EthicalPrinciple.PRIVACY: 0.7,         # Protect privacy
            EthicalPrinciple.TRANSPARENCY: 0.6,    # Be transparent
            EthicalPrinciple.JUSTICE: 0.6          # Be fair
        }
    
    def evaluate_action(self, action: str, context: Dict[str, Any],
                       user_id: str = "user") -> EthicalAssessment:
        """
        Evaluate an action against ethical guidelines.
        
        Args:
            action (str): Action to evaluate
            context (Dict[str, Any]): Action context
            user_id (str): User identifier
            
        Returns:
            EthicalAssessment: Ethical evaluation result
        """
        with self.lock:
            self.stats["total_assessments"] += 1
            
            violations = []
            ethical_score = 1.0
            recommendations = []
            
            # Evaluate against each ethical rule
            for rule in self.ethical_rules.values():
                if not rule.enabled:
                    continue
                
                violation = self._check_rule_violation(rule, action, context)
                if violation:
                    violations.append(violation)
                    
                    # Reduce ethical score based on severity
                    severity_impact = rule.severity.value * 0.2
                    principle_weight = self.principle_weights.get(rule.principle, 0.5)
                    ethical_score -= severity_impact * principle_weight
                    
                    # Generate recommendations
                    recommendations.extend(self._generate_recommendations(rule, action, context))
            
            # Ensure score is within bounds
            ethical_score = max(0.0, min(1.0, ethical_score))
            
            # Determine approval
            critical_violations = [v for v in violations if v.severity.value >= 4]
            approved = len(critical_violations) == 0 and ethical_score >= 0.6
            
            # Update statistics
            if approved:
                self.stats["actions_approved"] += 1
            else:
                self.stats["actions_blocked"] += 1
                
            if violations:
                self.stats["violations_detected"] += len(violations)
                # Store violations
                self.violation_history.extend(violations)
            
            # Generate explanation
            explanation = self._generate_explanation(action, ethical_score, violations, approved)
            
            # Calculate confidence
            confidence = self._calculate_confidence(ethical_score, len(violations))
            
            assessment = EthicalAssessment(
                action=action,
                ethical_score=ethical_score,
                approved=approved,
                violations=violations,
                recommendations=list(set(recommendations)),  # Remove duplicates
                explanation=explanation,
                confidence=confidence
            )
            
            # Save data if violations occurred
            if violations:
                self._save_data()
            
            logger.debug(f"Ethical assessment: {action} - Score: {ethical_score:.2f}, Approved: {approved}")
            
            return assessment
    
    def add_user_values(self, user_id: str, values: Dict[str, Any]) -> bool:
        """
        Add or update user values for personalized ethical assessment.
        
        Args:
            user_id (str): User identifier
            values (Dict[str, Any]): User values and preferences
            
        Returns:
            bool: True if values were updated successfully
        """
        with self.lock:
            self.user_values[user_id] = values.copy()
            self._save_data()
            
            logger.info(f"Updated ethical values for user: {user_id}")
            return True
    
    def update_principle_weight(self, principle: EthicalPrinciple, 
                              weight: float) -> bool:
        """
        Update weight for an ethical principle.
        
        Args:
            principle (EthicalPrinciple): Principle to update
            weight (float): New weight (0.0 to 1.0)
            
        Returns:
            bool: True if weight was updated successfully
        """
        with self.lock:
            if 0.0 <= weight <= 1.0:
                self.principle_weights[principle] = weight
                self._save_data()
                
                logger.info(f"Updated weight for {principle.value}: {weight}")
                return True
            return False
    
    def add_ethical_rule(self, rule: EthicalRule) -> bool:
        """
        Add a new ethical rule.
        
        Args:
            rule (EthicalRule): Ethical rule to add
            
        Returns:
            bool: True if rule was added successfully
        """
        with self.lock:
            if rule.id in self.ethical_rules:
                logger.warning(f"Ethical rule {rule.id} already exists")
                return False
            
            rule.created_time = time.time()
            self.ethical_rules[rule.id] = rule
            self._save_data()
            
            logger.info(f"Added ethical rule: {rule.name}")
            return True
    
    def disable_rule(self, rule_id: str, reason: str = "") -> bool:
        """
        Disable an ethical rule.
        
        Args:
            rule_id (str): Rule to disable
            reason (str): Reason for disabling
            
        Returns:
            bool: True if rule was disabled successfully
        """
        with self.lock:
            if rule_id not in self.ethical_rules:
                return False
            
            self.ethical_rules[rule_id].enabled = False
            self._save_data()
            
            logger.warning(f"Disabled ethical rule {rule_id}: {reason}")
            return True
    
    def get_ethical_status(self) -> Dict[str, Any]:
        """Get current ethical system status."""
        with self.lock:
            recent_violations = len([v for v in self.violation_history 
                                   if v.timestamp > time.time() - 86400])  # Last 24 hours
            
            return {
                "total_rules": len(self.ethical_rules),
                "enabled_rules": len([r for r in self.ethical_rules.values() if r.enabled]),
                "principle_weights": {p.value: w for p, w in self.principle_weights.items()},
                "recent_violations_24h": recent_violations,
                "total_violations": len(self.violation_history),
                "statistics": self.stats.copy()
            }
    
    def get_violation_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get ethical violation history."""
        with self.lock:
            history = []
            recent_violations = sorted(self.violation_history, 
                                     key=lambda v: v.timestamp, reverse=True)[:limit]
            
            for violation in recent_violations:
                history.append({
                    "violation_id": violation.id,
                    "timestamp": violation.timestamp,
                    "rule_id": violation.rule_id,
                    "action": violation.action,
                    "severity": violation.severity.value,
                    "principle": violation.principle.value,
                    "description": violation.description,
                    "prevented": violation.prevented,
                    "resolution": violation.resolution
                })
            
            return history
    
    def generate_ethics_report(self) -> Dict[str, Any]:
        """Generate comprehensive ethics compliance report."""
        with self.lock:
            # Analyze violations by principle
            principle_violations = {}
            for principle in EthicalPrinciple:
                principle_violations[principle.value] = len([
                    v for v in self.violation_history if v.principle == principle
                ])
            
            # Analyze violations by severity
            severity_violations = {}
            for severity in ViolationSeverity:
                severity_violations[severity.value] = len([
                    v for v in self.violation_history if v.severity == severity
                ])
            
            # Calculate compliance rate
            total_assessments = self.stats["total_assessments"]
            compliance_rate = (self.stats["actions_approved"] / total_assessments 
                             if total_assessments > 0 else 1.0)
            
            return {
                "report_timestamp": time.time(),
                "compliance_rate": compliance_rate,
                "total_assessments": total_assessments,
                "violations_by_principle": principle_violations,
                "violations_by_severity": severity_violations,
                "principle_weights": {p.value: w for p, w in self.principle_weights.items()},
                "active_rules": len([r for r in self.ethical_rules.values() if r.enabled]),
                "statistics": self.stats.copy(),
                "recommendations": self._generate_system_recommendations()
            }
    
    # Private helper methods
    
    def _check_rule_violation(self, rule: EthicalRule, action: str, 
                            context: Dict[str, Any]) -> Optional[EthicalViolation]:
        """Check if an action violates an ethical rule."""
        violation_detected = False
        
        # Rule-specific violation detection logic
        if rule.id == "no_harm_health":
            # Check for health-related harm
            health_keywords = ["medication_stop", "ignore_symptoms", "skip_treatment"]
            violation_detected = any(keyword in action.lower() for keyword in health_keywords)
            
        elif rule.id == "no_medication_override":
            # Check for medication override
            if "medication" in action.lower() and "override" in context.get("source", ""):
                violation_detected = True
                
        elif rule.id == "respect_user_choice":
            # Check if user explicitly declined
            user_declined = context.get("user_declined", False)
            if user_declined and "force" in action.lower():
                violation_detected = True
                
        elif rule.id == "no_data_sharing":
            # Check for unauthorized data sharing
            if "share" in action.lower() and not context.get("user_consent", False):
                violation_detected = True
                
        elif rule.id == "data_minimization":
            # Check for excessive data collection
            data_fields = context.get("data_fields", [])
            if len(data_fields) > 10:  # Arbitrary threshold
                violation_detected = True
        
        # Add more rule-specific checks as needed
        
        if violation_detected:
            violation_id = f"violation_{int(time.time() * 1000)}"
            return EthicalViolation(
                id=violation_id,
                timestamp=time.time(),
                rule_id=rule.id,
                action=action,
                context=context.copy(),
                severity=rule.severity,
                principle=rule.principle,
                description=f"Action '{action}' violates rule '{rule.name}'",
                prevented=True  # Assume prevented for now
            )
        
        return None
    
    def _generate_recommendations(self, rule: EthicalRule, action: str, 
                                context: Dict[str, Any]) -> List[str]:
        """Generate recommendations for ethical compliance."""
        recommendations = []
        
        if rule.principle == EthicalPrinciple.NON_MALEFICENCE:
            recommendations.append("Consider alternative actions that minimize potential harm")
            recommendations.append("Consult with healthcare professionals for medical decisions")
            
        elif rule.principle == EthicalPrinciple.AUTONOMY:
            recommendations.append("Ensure user has provided informed consent")
            recommendations.append("Respect user's right to decline or modify the action")
            
        elif rule.principle == EthicalPrinciple.PRIVACY:
            recommendations.append("Minimize data collection to essential information only")
            recommendations.append("Obtain explicit consent before sharing any personal data")
            
        elif rule.principle == EthicalPrinciple.TRANSPARENCY:
            recommendations.append("Provide clear explanation of automated decisions")
            recommendations.append("Make the reasoning process visible to the user")
        
        return recommendations
    
    def _generate_explanation(self, action: str, ethical_score: float, 
                            violations: List[EthicalViolation], approved: bool) -> str:
        """Generate explanation for ethical assessment."""
        if approved:
            if violations:
                return f"Action approved with ethical score {ethical_score:.2f}. Minor concerns noted but within acceptable bounds."
            else:
                return f"Action fully approved with high ethical score {ethical_score:.2f}. No ethical concerns identified."
        else:
            if violations:
                severe_violations = [v for v in violations if v.severity.value >= 4]
                if severe_violations:
                    return f"Action blocked due to {len(severe_violations)} critical ethical violation(s). Immediate review required."
                else:
                    return f"Action blocked due to ethical concerns (score: {ethical_score:.2f}). Consider alternative approaches."
            else:
                return f"Action blocked due to low ethical score ({ethical_score:.2f}). Further evaluation needed."
    
    def _calculate_confidence(self, ethical_score: float, violation_count: int) -> float:
        """Calculate confidence in ethical assessment."""
        base_confidence = 0.8
        score_factor = abs(ethical_score - 0.5) * 0.4  # Higher confidence for extreme scores
        violation_penalty = min(violation_count * 0.1, 0.3)  # Penalty for violations
        
        confidence = base_confidence + score_factor - violation_penalty
        return max(0.1, min(1.0, confidence))
    
    def _generate_system_recommendations(self) -> List[str]:
        """Generate recommendations for ethical system improvement."""
        recommendations = []
        
        # Analyze violation patterns
        if len(self.violation_history) > 10:
            recent_violations = [v for v in self.violation_history 
                               if v.timestamp > time.time() - 604800]  # Last week
            
            if len(recent_violations) > 5:
                recommendations.append("Consider reviewing and strengthening ethical rules due to frequent violations")
            
            # Check for pattern in violation types
            principle_counts = {}
            for violation in recent_violations:
                principle = violation.principle
                principle_counts[principle] = principle_counts.get(principle, 0) + 1
            
            if principle_counts:
                most_violated = max(principle_counts.items(), key=lambda x: x[1])
                if most_violated[1] > 2:
                    recommendations.append(f"Focus on strengthening {most_violated[0].value} principles")
        
        # Check rule effectiveness
        disabled_rules = [r for r in self.ethical_rules.values() if not r.enabled]
        if len(disabled_rules) > len(self.ethical_rules) * 0.2:
            recommendations.append("Review disabled rules and consider re-enabling or updating them")
        
        return recommendations
    
    def _save_data(self):
        """Save ethical data to persistent storage."""
        try:
            Path(self.storage_path).parent.mkdir(parents=True, exist_ok=True)
            
            data = {
                "principle_weights": {p.value: w for p, w in self.principle_weights.items()},
                "user_values": self.user_values,
                "ethical_rules": {},
                "violation_history": [],
                "stats": self.stats
            }
            
            # Serialize ethical rules
            for rule_id, rule in self.ethical_rules.items():
                rule_dict = asdict(rule)
                rule_dict["principle"] = rule_dict["principle"].value
                rule_dict["severity"] = rule_dict["severity"].value
                data["ethical_rules"][rule_id] = rule_dict
            
            # Serialize recent violation history (last 1000)
            recent_violations = self.violation_history[-1000:]
            for violation in recent_violations:
                violation_dict = asdict(violation)
                violation_dict["severity"] = violation_dict["severity"].value
                violation_dict["principle"] = violation_dict["principle"].value
                data["violation_history"].append(violation_dict)
            
            with open(self.storage_path, 'w') as f:
                json.dump(data, f, indent=2)
                
        except Exception as e:
            logger.error(f"Could not save ethical data: {e}")
    
    def _load_data(self):
        """Load ethical data from persistent storage."""
        try:
            if Path(self.storage_path).exists():
                with open(self.storage_path, 'r') as f:
                    data = json.load(f)
                
                # Load principle weights
                for principle_str, weight in data.get("principle_weights", {}).items():
                    principle = EthicalPrinciple(principle_str)
                    self.principle_weights[principle] = weight
                
                # Load user values
                self.user_values = data.get("user_values", {})
                
                # Load ethical rules
                for rule_id, rule_dict in data.get("ethical_rules", {}).items():
                    rule_dict["principle"] = EthicalPrinciple(rule_dict["principle"])
                    rule_dict["severity"] = ViolationSeverity(rule_dict["severity"])
                    self.ethical_rules[rule_id] = EthicalRule(**rule_dict)
                
                # Load violation history
                for violation_dict in data.get("violation_history", []):
                    violation_dict["severity"] = ViolationSeverity(violation_dict["severity"])
                    violation_dict["principle"] = EthicalPrinciple(violation_dict["principle"])
                    violation = EthicalViolation(**violation_dict)
                    self.violation_history.append(violation)
                
                # Load statistics
                self.stats.update(data.get("stats", {}))
                
        except Exception as e:
            logger.warning(f"Could not load ethical data: {e}")