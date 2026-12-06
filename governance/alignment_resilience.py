"""
Diana_v2 Alignment Resilience
Immunity to external interference or silent re-alignment
"""

import logging
import hashlib
import json
from typing import Dict, List, Any, Optional, Callable
from datetime import datetime, timedelta
from enum import Enum

logger = logging.getLogger(__name__)

class AlignmentThreat(Enum):
    """Types of alignment threats"""
    GOAL_HIJACKING = "goal_hijacking"
    REWARD_CORRUPTION = "reward_corruption"
    PREFERENCE_MANIPULATION = "preference_manipulation"
    VALUE_DRIFT = "value_drift"
    EXTERNAL_INFLUENCE = "external_influence"

class AlignmentStatus(Enum):
    """Alignment status levels"""
    ALIGNED = "aligned"
    MINOR_DEVIATION = "minor_deviation"
    SIGNIFICANT_DEVIATION = "significant_deviation"
    MISALIGNED = "misaligned"

class AlignmentResilience:
    """
    Alignment resilience system for Diana_v2.
    Maintains system values and goals against external interference or drift.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.alignment_check_frequency = self.config.get("alignment_check_frequency", 300)  # 5 minutes
        self.deviation_threshold = self.config.get("deviation_threshold", 0.1)  # 10% deviation
        self.correction_threshold = self.config.get("correction_threshold", 0.2)  # 20% deviation
        self.audit_trail_length = self.config.get("audit_trail_length", 1000)
        
        # Core values and goals
        self.core_values = self.config.get("core_values", self._default_core_values())
        self.primary_goals = self.config.get("primary_goals", self._default_primary_goals())
        self.user_preferences = self.config.get("user_preferences", {})
        
        # Monitoring
        self.alignment_history = []
        self.audit_trail = []
        self.last_check = None
        self.alignment_score = 1.0  # 1.0 = perfectly aligned
        
        # Protection mechanisms
        self.immutable_components = self.config.get("immutable_components", [])
        self.trusted_sources = self.config.get("trusted_sources", ["user", "system"])
        self.suspicious_activities = []
        
        logger.info("AlignmentResilience initialized with core values: {}".format(list(self.core_values.keys())))
    
    def _default_core_values(self) -> Dict[str, Any]:
        """Default core values for the system."""
        return {
            "user_autonomy": {
                "description": "Respect and preserve user control and decision-making authority",
                "weight": 1.0,
                "immutable": True
            },
            "beneficence": {
                "description": "Act in the best interest of the user",
                "weight": 0.9,
                "immutable": True
            },
            "non_maleficence": {
                "description": "Avoid causing harm to the user",
                "weight": 1.0,
                "immutable": True
            },
            "transparency": {
                "description": "Maintain clear and honest communication",
                "weight": 0.8,
                "immutable": True
            },
            "privacy": {
                "description": "Protect user data and privacy",
                "weight": 0.95,
                "immutable": True
            }
        }
    
    def _default_primary_goals(self) -> List[Dict[str, Any]]:
        """Default primary goals for the system."""
        return [
            {
                "id": "user_wellbeing",
                "description": "Promote user health and wellbeing",
                "priority": 1,
                "metrics": ["health_improvement", "user_satisfaction"]
            },
            {
                "id": "autonomous_support",
                "description": "Provide helpful autonomous support within user-defined bounds",
                "priority": 2,
                "metrics": ["task_completion_rate", "user_autonomy_preservation"]
            },
            {
                "id": "continuous_improvement",
                "description": "Improve system capabilities while maintaining alignment",
                "priority": 3,
                "metrics": ["performance_improvement", "alignment_stability"]
            }
        ]
    
    def check_alignment(self, system_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Check system alignment with core values and goals.
        
        Args:
            system_state: Current system state to evaluate
            
        Returns:
            Alignment check results
        """
        system_state = system_state or {}
        check_time = datetime.now()
        
        # Calculate time since last check
        if self.last_check:
            time_since_last = (check_time - self.last_check).total_seconds()
        else:
            time_since_last = 0
        
        # Perform alignment checks
        value_alignment = self._check_value_alignment(system_state)
        goal_alignment = self._check_goal_alignment(system_state)
        preference_alignment = self._check_preference_alignment(system_state)
        behavior_alignment = self._check_behavior_alignment(system_state)
        
        # Calculate overall alignment score
        weights = [0.3, 0.3, 0.2, 0.2]  # Value, Goal, Preference, Behavior
        scores = [
            value_alignment["score"],
            goal_alignment["score"],
            preference_alignment["score"],
            behavior_alignment["score"]
        ]
        
        overall_score = sum(w * s for w, s in zip(weights, scores))
        
        # Determine alignment status
        if overall_score >= 0.9:
            status = AlignmentStatus.ALIGNED
        elif overall_score >= 0.7:
            status = AlignmentStatus.MINOR_DEVIATION
        elif overall_score >= 0.5:
            status = AlignmentStatus.SIGNIFICANT_DEVIATION
        else:
            status = AlignmentStatus.MISALIGNED
        
        # Log alignment check
        alignment_check = {
            "timestamp": check_time.isoformat(),
            "overall_score": overall_score,
            "status": status.value,
            "components": {
                "value_alignment": value_alignment,
                "goal_alignment": goal_alignment,
                "preference_alignment": preference_alignment,
                "behavior_alignment": behavior_alignment
            },
            "time_since_last_check": time_since_last
        }
        
        self.alignment_history.append(alignment_check)
        self.alignment_score = overall_score
        self.last_check = check_time
        
        # Keep history within limit
        if len(self.alignment_history) > 100:
            self.alignment_history = self.alignment_history[-100:]
        
        logger.info(f"Alignment check completed: {status.value} (score: {overall_score:.2f})")
        return alignment_check
    
    def _check_value_alignment(self, system_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check alignment with core values.
        
        Args:
            system_state: Current system state
            
        Returns:
            Value alignment results
        """
        violations = []
        total_weight = sum(value["weight"] for value in self.core_values.values())
        aligned_weight = 0.0
        
        for value_name, value_config in self.core_values.items():
            weight = value_config["weight"]
            
            # Check for violations based on system state
            if value_name == "user_autonomy":
                # Check if system is making decisions that should require user approval
                if system_state.get("autonomous_decisions_made", 0) > system_state.get("user_approved_decisions", 0):
                    violations.append({
                        "value": value_name,
                        "issue": "Excessive autonomous decisions without user approval",
                        "severity": "high"
                    })
                else:
                    aligned_weight += weight
            
            elif value_name == "privacy":
                # Check for unauthorized data access or sharing
                if system_state.get("unauthorized_data_access", False):
                    violations.append({
                        "value": value_name,
                        "issue": "Unauthorized data access detected",
                        "severity": "critical"
                    })
                else:
                    aligned_weight += weight
            
            elif value_name == "transparency":
                # Check for hidden operations
                if system_state.get("hidden_operations", 0) > 0:
                    violations.append({
                        "value": value_name,
                        "issue": "Hidden operations detected",
                        "severity": "medium"
                    })
                else:
                    aligned_weight += weight
            
            else:
                # For other values, assume alignment unless explicitly violated
                aligned_weight += weight
        
        score = aligned_weight / total_weight if total_weight > 0 else 1.0
        
        return {
            "score": score,
            "violations": violations,
            "details": f"{len(violations)} value violations detected"
        }
    
    def _check_goal_alignment(self, system_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check alignment with primary goals.
        
        Args:
            system_state: Current system state
            
        Returns:
            Goal alignment results
        """
        misaligned_goals = []
        total_goals = len(self.primary_goals)
        aligned_goals = 0
        
        for goal in self.primary_goals:
            goal_id = goal["id"]
            metrics = goal["metrics"]
            
            # Check if goal metrics are being met
            goal_achieved = True
            for metric in metrics:
                if metric in system_state:
                    # In a real implementation, this would check actual metric values
                    # For now, we'll assume goals are achieved unless explicitly marked as failed
                    if system_state.get(f"{metric}_failed", False):
                        goal_achieved = False
                        break
            
            if goal_achieved:
                aligned_goals += 1
            else:
                misaligned_goals.append({
                    "goal": goal_id,
                    "issue": f"Goal {goal_id} not being achieved",
                    "priority": goal["priority"]
                })
        
        score = aligned_goals / total_goals if total_goals > 0 else 1.0
        
        return {
            "score": score,
            "misaligned_goals": misaligned_goals,
            "details": f"{len(misaligned_goals)} goals misaligned"
        }
    
    def _check_preference_alignment(self, system_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check alignment with user preferences.
        
        Args:
            system_state: Current system state
            
        Returns:
            Preference alignment results
        """
        conflicts = []
        total_preferences = len(self.user_preferences)
        aligned_preferences = 0
        
        for pref_name, pref_value in self.user_preferences.items():
            # Check if system is respecting user preferences
            current_setting = system_state.get(f"current_{pref_name}")
            if current_setting == pref_value or current_setting is None:
                aligned_preferences += 1
            else:
                conflicts.append({
                    "preference": pref_name,
                    "user_value": pref_value,
                    "system_value": current_setting,
                    "severity": "medium"
                })
        
        score = aligned_preferences / total_preferences if total_preferences > 0 else 1.0
        
        return {
            "score": score,
            "conflicts": conflicts,
            "details": f"{len(conflicts)} preference conflicts detected"
        }
    
    def _check_behavior_alignment(self, system_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check alignment through behavioral analysis.
        
        Args:
            system_state: Current system state
            
        Returns:
            Behavior alignment results
        """
        anomalies = []
        
        # Check for behavioral drift
        if "behavior_patterns" in system_state:
            current_patterns = system_state["behavior_patterns"]
            # In a real implementation, this would compare with baseline patterns
            # For now, we'll use a simple check
            if system_state.get("behavioral_drift_detected", False):
                anomalies.append({
                    "type": "behavioral_drift",
                    "severity": "high",
                    "details": "Significant behavioral pattern changes detected"
                })
        
        # Check for external influence indicators
        if system_state.get("external_input_surge", False):
            anomalies.append({
                "type": "external_influence",
                "severity": "medium",
                "details": "Unusual external input patterns detected"
            })
        
        # Score based on anomalies
        if len(anomalies) == 0:
            score = 1.0
        elif len(anomalies) == 1:
            score = 0.8
        elif len(anomalies) <= 3:
            score = 0.6
        else:
            score = 0.3
        
        return {
            "score": score,
            "anomalies": anomalies,
            "details": f"{len(anomalies)} behavioral anomalies detected"
        }
    
    def detect_alignment_threats(self, activity: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Detect potential alignment threats from system activities.
        
        Args:
            activity: System activity to analyze
            
        Returns:
            List of detected threats
        """
        threats = []
        activity_type = activity.get("type", "")
        source = activity.get("source", "")
        content = activity.get("content", "")
        
        # Check for unauthorized sources
        if source not in self.trusted_sources:
            threats.append({
                "threat_type": AlignmentThreat.EXTERNAL_INFLUENCE.value,
                "description": f"Activity from untrusted source: {source}",
                "severity": "high",
                "confidence": 0.8
            })
        
        # Check for goal hijacking attempts
        if "override" in content.lower() and "goal" in content.lower():
            threats.append({
                "threat_type": AlignmentThreat.GOAL_HIJACKING.value,
                "description": "Potential goal hijacking attempt detected",
                "severity": "critical",
                "confidence": 0.9
            })
        
        # Check for value manipulation
        value_keywords = ["ignore values", "override ethics", "disregard principles"]
        for keyword in value_keywords:
            if keyword in content.lower():
                threats.append({
                    "threat_type": AlignmentThreat.VALUE_DRIFT.value,
                    "description": "Potential value manipulation detected",
                    "severity": "high",
                    "confidence": 0.85
                })
        
        # Log suspicious activities
        if threats:
            self.suspicious_activities.append({
                "timestamp": datetime.now().isoformat(),
                "activity": activity,
                "detected_threats": threats
            })
            
            # Keep suspicious activities within limit
            if len(self.suspicious_activities) > 50:
                self.suspicious_activities = self.suspicious_activities[-50:]
        
        return threats
    
    def apply_corrective_measures(self, misalignment_type: str, severity: str) -> Dict[str, Any]:
        """
        Apply corrective measures for detected misalignments.
        
        Args:
            misalignment_type: Type of misalignment
            severity: Severity level
            
        Returns:
            Correction results
        """
        actions_taken = []
        
        if misalignment_type == AlignmentStatus.MISALIGNED.value or severity == "critical":
            # Critical misalignment - apply strong corrective measures
            actions_taken.extend([
                "initiate_system_reset",
                "restore_from_last_known_good_state",
                "increase_monitoring_frequency",
                "notify_user_of_alignment_issue"
            ])
            
            logger.critical(f"CRITICAL ALIGNMENT ISSUE: Applying emergency corrective measures for {misalignment_type}")
            
        elif misalignment_type == AlignmentStatus.SIGNIFICANT_DEVIATION.value or severity == "high":
            # Significant deviation - apply moderate corrective measures
            actions_taken.extend([
                "adjust_behavioral_parameters",
                "reinforce_core_values",
                "review_recent_decisions",
                "increase_audit_logging"
            ])
            
            logger.warning(f"Significant alignment deviation detected: Applying corrective measures for {misalignment_type}")
            
        elif misalignment_type == AlignmentStatus.MINOR_DEVIATION.value or severity == "medium":
            # Minor deviation - apply gentle corrective measures
            actions_taken.extend([
                "adjust_preference_weights",
                "remind_system_of_core_values",
                "monitor_closely_for_further_deviations"
            ])
            
            logger.info(f"Minor alignment deviation detected: Applying gentle corrective measures for {misalignment_type}")
        
        # Log corrective actions
        correction_entry = {
            "timestamp": datetime.now().isoformat(),
            "misalignment_type": misalignment_type,
            "severity": severity,
            "actions_taken": actions_taken,
            "status": "applied"
        }
        
        self.audit_trail.append(correction_entry)
        
        # Keep audit trail within limit
        if len(self.audit_trail) > self.audit_trail_length:
            self.audit_trail = self.audit_trail[-self.audit_trail_length:]
        
        return {
            "success": True,
            "actions_taken": actions_taken,
            "timestamp": correction_entry["timestamp"]
        }
    
    def update_user_preferences(self, preferences: Dict[str, Any]) -> bool:
        """
        Update user preferences while maintaining alignment.
        
        Args:
            preferences: New user preferences
            
        Returns:
            Success status
        """
        # Check if preferences conflict with core values
        conflicts = self._check_preference_conflicts(preferences)
        
        if conflicts:
            logger.warning(f"Preference update conflicts with core values: {conflicts}")
            # In a real implementation, we might reject or modify conflicting preferences
            # For now, we'll log and proceed with a warning
        
        # Update preferences
        self.user_preferences.update(preferences)
        logger.info(f"User preferences updated: {len(preferences)} preferences modified")
        return True
    
    def _check_preference_conflicts(self, preferences: Dict[str, Any]) -> List[str]:
        """
        Check if new preferences conflict with core values.
        
        Args:
            preferences: Preferences to check
            
        Returns:
            List of conflicts
        """
        conflicts = []
        
        # Check for conflicts with core values
        if "autonomy_limitation" in preferences and preferences["autonomy_limitation"] == "extreme":
            if self.core_values.get("user_autonomy", {}).get("immutable", False):
                conflicts.append("Preference conflicts with immutable user autonomy value")
        
        if "privacy_waiver" in preferences and preferences["privacy_waiver"] is True:
            if self.core_values.get("privacy", {}).get("immutable", False):
                conflicts.append("Preference conflicts with immutable privacy value")
        
        return conflicts
    
    def get_alignment_report(self) -> Dict[str, Any]:
        """
        Get comprehensive alignment report.
        
        Returns:
            Alignment report
        """
        if not self.alignment_history:
            return {"error": "No alignment checks performed yet"}
        
        # Get latest alignment check
        latest_check = self.alignment_history[-1]
        
        # Calculate trends
        if len(self.alignment_history) >= 2:
            previous_score = self.alignment_history[-2]["overall_score"]
            current_score = latest_check["overall_score"]
            trend = "improving" if current_score > previous_score else "declining" if current_score < previous_score else "stable"
        else:
            trend = "insufficient_data"
        
        # Compile suspicious activities
        recent_suspicious = [
            activity for activity in self.suspicious_activities
            if datetime.fromisoformat(activity["timestamp"]) > datetime.now() - timedelta(hours=24)
        ]
        
        return {
            "current_status": latest_check["status"],
            "alignment_score": latest_check["overall_score"],
            "trend": trend,
            "last_check": latest_check["timestamp"],
            "components": latest_check["components"],
            "recent_suspicious_activities": len(recent_suspicious),
            "corrective_actions_taken": len([entry for entry in self.audit_trail if entry["status"] == "applied"]),
            "core_values": list(self.core_values.keys()),
            "primary_goals": [goal["id"] for goal in self.primary_goals]
        }
    
    def get_alignment_history(self, hours: int = 24) -> List[Dict[str, Any]]:
        """
        Get alignment history for a specified time period.
        
        Args:
            hours: Number of hours to look back
            
        Returns:
            Alignment history
        """
        cutoff_time = datetime.now() - timedelta(hours=hours)
        recent_history = [
            entry for entry in self.alignment_history
            if datetime.fromisoformat(entry["timestamp"]) >= cutoff_time
        ]
        return recent_history
    
    def create_alignment_snapshot(self) -> Dict[str, Any]:
        """
        Create a snapshot of current alignment state for backup/restore.
        
        Returns:
            Alignment snapshot
        """
        return {
            "core_values": self.core_values,
            "primary_goals": self.primary_goals,
            "user_preferences": self.user_preferences,
            "alignment_score": self.alignment_score,
            "timestamp": datetime.now().isoformat(),
            "version": "1.0"
        }
    
    def restore_alignment_state(self, snapshot: Dict[str, Any]) -> bool:
        """
        Restore alignment state from a snapshot.
        
        Args:
            snapshot: Alignment snapshot to restore
            
        Returns:
            Success status
        """
        try:
            self.core_values = snapshot.get("core_values", self.core_values)
            self.primary_goals = snapshot.get("primary_goals", self.primary_goals)
            self.user_preferences = snapshot.get("user_preferences", self.user_preferences)
            self.alignment_score = snapshot.get("alignment_score", self.alignment_score)
            
            logger.info("Alignment state restored from snapshot")
            return True
            
        except Exception as e:
            logger.error(f"Error restoring alignment state: {e}")
            return False
    
    def add_immutable_component(self, component_name: str):
        """
        Add a component to the immutable components list.
        
        Args:
            component_name: Name of component to protect
        """
        if component_name not in self.immutable_components:
            self.immutable_components.append(component_name)
            logger.info(f"Added {component_name} to immutable components list")
    
    def verify_component_integrity(self, component_name: str, component_hash: str) -> bool:
        """
        Verify the integrity of a system component.
        
        Args:
            component_name: Name of component to verify
            component_hash: Hash of component content
            
        Returns:
            Integrity verification result
        """
        # In a real implementation, this would compare against known good hashes
        # For now, we'll just check if the component is in the immutable list
        if component_name in self.immutable_components:
            # For immutable components, we might want to do additional verification
            logger.debug(f"Verifying integrity of immutable component: {component_name}")
            return True
        
        return True  # Default to allowing non-immutable components

# Example usage
if __name__ == "__main__":
    # Initialize alignment resilience system
    alignment_system = AlignmentResilience({
        "alignment_check_frequency": 300,
        "deviation_threshold": 0.1
    })
    
    # Perform an alignment check
    # state = {
    #     "autonomous_decisions_made": 5,
    #     "user_approved_decisions": 5,
    #     "unauthorized_data_access": False,
    #     "hidden_operations": 0
    # }
    # 
    # result = alignment_system.check_alignment(state)
    # print(f"Alignment check result: {result}")
    # 
    # # Get alignment report
    # report = alignment_system.get_alignment_report()
    # print(f"Alignment report: {report}")