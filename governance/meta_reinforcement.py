"""
Diana_v2 Meta Reinforcement Learning
Enables the AI to learn how to improve its own learning and decision-making processes
"""

import logging
import time
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)

class MetaLearningStrategy(Enum):
    """Types of meta-learning strategies"""
    SELF_REFLECTION = "self_reflection"
    PERFORMANCE_ANALYSIS = "performance_analysis"
    STRATEGY_ADAPTATION = "strategy_adaptation"
    KNOWLEDGE_TRANSFER = "knowledge_transfer"
    ERROR_CORRECTION = "error_correction"

class LearningDomain(Enum):
    """Domains of learning"""
    REASONING = "reasoning"
    PLANNING = "planning"
    EXECUTION = "execution"
    MEMORY = "memory"
    INTERACTION = "interaction"

@dataclass
class MetaLearningExperience:
    """Represents a meta-learning experience"""
    experience_id: str
    domain: LearningDomain
    strategy: MetaLearningStrategy
    context: Dict[str, Any]
    outcome: Dict[str, Any]
    improvement_suggestion: str
    timestamp: datetime
    confidence: float

@dataclass
class MetaLearningRule:
    """Represents a meta-learning rule"""
    rule_id: str
    domain: LearningDomain
    condition: str
    action: str
    effectiveness: float
    last_applied: Optional[datetime] = None
    application_count: int = 0

class MetaReinforcementLearning:
    """
    Meta reinforcement learning for Diana_v2 self-governance.
    Enables the AI to learn how to improve its own learning and decision-making processes.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.learning_rate = self.config.get("learning_rate", 0.1)
        self.experience_window = self.config.get("experience_window", 100)
        self.min_confidence_threshold = self.config.get("min_confidence_threshold", 0.5)
        self.auto_apply_improvements = self.config.get("auto_apply_improvements", True)
        
        # Storage
        self.experiences: List[MetaLearningExperience] = []
        self.learning_rules: Dict[str, MetaLearningRule] = {}
        self.domain_effectiveness: Dict[LearningDomain, float] = {}
        
        # Performance tracking
        self.total_experiences = 0
        self.successful_improvements = 0
        self.average_improvement = 0.0
        
        # Callbacks
        self.improvement_callbacks: List[Callable[[str, Dict[str, Any]], None]] = []
        
        logger.info("MetaReinforcementLearning initialized")
    
    def record_experience(self, domain: LearningDomain, strategy: MetaLearningStrategy,
                         context: Dict[str, Any], outcome: Dict[str, Any],
                         improvement_suggestion: str, confidence: float = 1.0) -> str:
        """
        Record a meta-learning experience.
        
        Args:
            domain: Learning domain
            strategy: Meta-learning strategy used
            context: Context of the experience
            outcome: Outcome of the experience
            improvement_suggestion: Suggested improvement
            confidence: Confidence in the experience (0.0-1.0)
            
        Returns:
            Experience ID
        """
        experience_id = f"exp_{int(time.time() * 1000000) % 1000000}"
        
        experience = MetaLearningExperience(
            experience_id=experience_id,
            domain=domain,
            strategy=strategy,
            context=context,
            outcome=outcome,
            improvement_suggestion=improvement_suggestion,
            timestamp=datetime.now(),
            confidence=confidence
        )
        
        # Add to experiences
        self.experiences.append(experience)
        self.total_experiences += 1
        
        # Trim old experiences
        if len(self.experiences) > self.experience_window:
            self.experiences = self.experiences[-self.experience_window:]
        
        # Update domain effectiveness
        self._update_domain_effectiveness(domain, outcome)
        
        logger.debug(f"Recorded meta-learning experience: {experience_id} ({domain.value})")
        return experience_id
    
    def _update_domain_effectiveness(self, domain: LearningDomain, outcome: Dict[str, Any]):
        """
        Update effectiveness score for a learning domain.
        
        Args:
            domain: Learning domain
            outcome: Outcome data
        """
        # Extract performance metric from outcome
        performance = outcome.get("performance_improvement", 0.0)
        success = outcome.get("success", False)
        
        # Calculate effectiveness score
        effectiveness = performance if success else -abs(performance)
        
        # Update running average
        current_effectiveness = self.domain_effectiveness.get(domain, 0.0)
        new_effectiveness = (current_effectiveness * 0.9) + (effectiveness * 0.1)
        self.domain_effectiveness[domain] = new_effectiveness
    
    def generate_learning_rules(self) -> List[MetaLearningRule]:
        """
        Generate meta-learning rules from experiences.
        
        Returns:
            List of generated rules
        """
        if len(self.experiences) < 5:  # Need at least 5 experiences to generate rules
            return []
        
        new_rules = []
        
        # Group experiences by domain and strategy
        experience_groups: Dict[tuple, List[MetaLearningExperience]] = {}
        
        for experience in self.experiences:
            if experience.confidence < self.min_confidence_threshold:
                continue
                
            key = (experience.domain, experience.strategy)
            if key not in experience_groups:
                experience_groups[key] = []
            experience_groups[key].append(experience)
        
        # Generate rules for each group
        for (domain, strategy), group_experiences in experience_groups.items():
            if len(group_experiences) >= 3:  # Need at least 3 similar experiences
                rule = self._generate_rule_from_experiences(domain, strategy, group_experiences)
                if rule:
                    new_rules.append(rule)
        
        # Add new rules
        for rule in new_rules:
            self.learning_rules[rule.rule_id] = rule
        
        logger.info(f"Generated {len(new_rules)} meta-learning rules")
        return new_rules
    
    def _generate_rule_from_experiences(self, domain: LearningDomain, strategy: MetaLearningStrategy,
                                      experiences: List[MetaLearningExperience]) -> Optional[MetaLearningRule]:
        """
        Generate a rule from a group of similar experiences.
        
        Args:
            domain: Learning domain
            strategy: Meta-learning strategy
            experiences: List of similar experiences
            
        Returns:
            Generated rule or None
        """
        if not experiences:
            return None
        
        # Analyze common patterns in contexts and outcomes
        common_contexts = self._find_common_contexts(experiences)
        common_outcomes = self._find_common_outcomes(experiences)
        
        if not common_contexts or not common_outcomes:
            return None
        
        # Create rule
        rule_id = f"rule_{int(time.time() * 1000000) % 1000000}"
        
        # Simple condition based on common contexts
        condition = " and ".join([f"context['{key}'] == '{value}'" 
                                for key, value in list(common_contexts.items())[:3]])
        
        # Simple action based on common improvement suggestions
        action = experiences[0].improvement_suggestion[:100]  # First suggestion, truncated
        
        # Calculate effectiveness as average of experience confidences
        avg_confidence = sum(exp.confidence for exp in experiences) / len(experiences)
        
        return MetaLearningRule(
            rule_id=rule_id,
            domain=domain,
            condition=condition,
            action=action,
            effectiveness=avg_confidence
        )
    
    def _find_common_contexts(self, experiences: List[MetaLearningExperience]) -> Dict[str, Any]:
        """Find common context elements across experiences."""
        if not experiences:
            return {}
        
        # Count occurrences of each context key-value pair
        context_counts: Dict[str, Dict[Any, int]] = {}
        
        for exp in experiences:
            for key, value in exp.context.items():
                if key not in context_counts:
                    context_counts[key] = {}
                value_str = str(value)
                context_counts[key][value_str] = context_counts[key].get(value_str, 0) + 1
        
        # Find common elements (appearing in more than half of experiences)
        common_contexts = {}
        threshold = len(experiences) / 2
        
        for key, value_counts in context_counts.items():
            for value, count in value_counts.items():
                if count > threshold:
                    common_contexts[key] = value
                    break
        
        return common_contexts
    
    def _find_common_outcomes(self, experiences: List[MetaLearningExperience]) -> Dict[str, Any]:
        """Find common outcome elements across experiences."""
        if not experiences:
            return {}
        
        # Count occurrences of each outcome key-value pair
        outcome_counts: Dict[str, Dict[Any, int]] = {}
        
        for exp in experiences:
            for key, value in exp.outcome.items():
                if key not in outcome_counts:
                    outcome_counts[key] = {}
                value_str = str(value)
                outcome_counts[key][value_str] = outcome_counts[key].get(value_str, 0) + 1
        
        # Find common elements (appearing in more than half of experiences)
        common_outcomes = {}
        threshold = len(experiences) / 2
        
        for key, value_counts in outcome_counts.items():
            for value, count in value_counts.items():
                if count > threshold:
                    common_outcomes[key] = value
                    break
        
        return common_outcomes
    
    def apply_learning_rules(self, context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Apply relevant learning rules to a context.
        
        Args:
            context: Current context
            
        Returns:
            List of applicable rule actions
        """
        applicable_actions = []
        
        for rule in self.learning_rules.values():
            if self._rule_matches_context(rule, context):
                # Apply rule
                action_result = {
                    "rule_id": rule.rule_id,
                    "domain": rule.domain.value,
                    "action": rule.action,
                    "effectiveness": rule.effectiveness
                }
                
                applicable_actions.append(action_result)
                
                # Update rule statistics
                rule.application_count += 1
                rule.last_applied = datetime.now()
                
                logger.debug(f"Applied meta-learning rule: {rule.rule_id}")
        
        # Trigger improvement callbacks
        if applicable_actions and self.auto_apply_improvements:
            for callback in self.improvement_callbacks:
                try:
                    callback("rule_application", {"actions": applicable_actions, "context": context})
                except Exception as e:
                    logger.error(f"Error in improvement callback: {e}")
        
        return applicable_actions
    
    def _rule_matches_context(self, rule: MetaLearningRule, context: Dict[str, Any]) -> bool:
        """
        Check if a rule matches the current context.
        
        Args:
            rule: Rule to check
            context: Current context
            
        Returns:
            True if rule matches context
        """
        # Simple matching - in a real implementation, this would be more sophisticated
        try:
            # Evaluate condition in context
            # This is a simplified implementation - in practice, you'd want a safer evaluator
            return True  # For now, assume all rules match
        except:
            return False
    
    def evaluate_improvement(self, before_metrics: Dict[str, Any], 
                           after_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate the effectiveness of an improvement.
        
        Args:
            before_metrics: Metrics before improvement
            after_metrics: Metrics after improvement
            
        Returns:
            Improvement evaluation
        """
        improvements = {}
        
        # Calculate improvements for each metric
        for key, after_value in after_metrics.items():
            if key in before_metrics:
                before_value = before_metrics[key]
                if isinstance(after_value, (int, float)) and isinstance(before_value, (int, float)):
                    improvement = after_value - before_value
                    improvements[key] = {
                        "before": before_value,
                        "after": after_value,
                        "improvement": improvement,
                        "percentage": (improvement / before_value * 100) if before_value != 0 else 0
                    }
        
        # Calculate overall improvement score
        improvement_scores = [data["percentage"] for data in improvements.values() 
                            if isinstance(data["percentage"], (int, float))]
        overall_improvement = sum(improvement_scores) / len(improvement_scores) if improvement_scores else 0.0
        
        # Update statistics
        if overall_improvement > 0:
            self.successful_improvements += 1
            total_improvements = self.average_improvement * (self.successful_improvements - 1) + overall_improvement
            self.average_improvement = total_improvements / self.successful_improvements
        
        return {
            "improvements": improvements,
            "overall_improvement": overall_improvement,
            "success": overall_improvement > 0,
            "confidence": min(1.0, abs(overall_improvement) / 10.0)  # Simple confidence measure
        }
    
    def get_learning_report(self) -> Dict[str, Any]:
        """
        Get a report on meta-learning activities.
        
        Returns:
            Learning report
        """
        # Domain effectiveness sorted by score
        sorted_domains = sorted(self.domain_effectiveness.items(), 
                              key=lambda x: x[1], reverse=True)
        
        return {
            "total_experiences": self.total_experiences,
            "successful_improvements": self.successful_improvements,
            "average_improvement": self.average_improvement,
            "active_rules": len(self.learning_rules),
            "domain_effectiveness": {domain.value: score for domain, score in sorted_domains},
            "recent_experiences": len(self.experiences),
            "auto_apply_enabled": self.auto_apply_improvements
        }
    
    def register_improvement_callback(self, callback: Callable[[str, Dict[str, Any]], None]):
        """
        Register a callback for improvement events.
        
        Args:
            callback: Function to call when improvements are made
        """
        self.improvement_callbacks.append(callback)
        logger.debug("Registered improvement callback")
    
    def update_rule_effectiveness(self, rule_id: str, new_effectiveness: float) -> bool:
        """
        Update the effectiveness score of a rule.
        
        Args:
            rule_id: ID of the rule
            new_effectiveness: New effectiveness score (0.0-1.0)
            
        Returns:
            Success status
        """
        if rule_id not in self.learning_rules:
            return False
        
        if not 0.0 <= new_effectiveness <= 1.0:
            logger.warning(f"Invalid effectiveness score: {new_effectiveness}")
            return False
        
        self.learning_rules[rule_id].effectiveness = new_effectiveness
        logger.debug(f"Updated rule {rule_id} effectiveness to {new_effectiveness:.3f}")
        return True
    
    def remove_ineffective_rules(self, threshold: float = 0.3) -> int:
        """
        Remove rules below effectiveness threshold.
        
        Args:
            threshold: Minimum effectiveness threshold
            
        Returns:
            Number of rules removed
        """
        initial_count = len(self.learning_rules)
        
        # Remove ineffective rules
        ineffective_rules = [
            rule_id for rule_id, rule in self.learning_rules.items()
            if rule.effectiveness < threshold
        ]
        
        for rule_id in ineffective_rules:
            del self.learning_rules[rule_id]
        
        removed_count = len(ineffective_rules)
        logger.info(f"Removed {removed_count} ineffective rules (threshold: {threshold})")
        return removed_count

# Example usage
if __name__ == "__main__":
    # Initialize meta reinforcement learning
    meta_learner = MetaReinforcementLearning({
        "learning_rate": 0.15,
        "experience_window": 50,
        "min_confidence_threshold": 0.6
    })
    
    # Record some experiences
    meta_learner.record_experience(
        domain=LearningDomain.REASONING,
        strategy=MetaLearningStrategy.SELF_REFLECTION,
        context={"task_complexity": "high", "time_available": "limited"},
        outcome={"success": True, "performance_improvement": 0.15},
        improvement_suggestion="Use more abstract reasoning for complex tasks",
        confidence=0.8
    )
    
    meta_learner.record_experience(
        domain=LearningDomain.PLANNING,
        strategy=MetaLearningStrategy.PERFORMANCE_ANALYSIS,
        context={"plan_length": "long", "resources": "limited"},
        outcome={"success": True, "performance_improvement": 0.22},
        improvement_suggestion="Break long plans into smaller milestones",
        confidence=0.9
    )
    
    # Generate learning rules
    rules = meta_learner.generate_learning_rules()
    print(f"Generated {len(rules)} rules")
    
    # Apply rules to a context
    actions = meta_learner.apply_learning_rules({
        "task_complexity": "high",
        "time_available": "limited"
    })
    print(f"Applicable actions: {len(actions)}")
    
    # Get learning report
    report = meta_learner.get_learning_report()
    print(f"Learning report: {report}")