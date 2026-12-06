"""
Surprise Detection for Diana v2 Reasoning System

Identifies unexpected patterns and anomaly detection to enhance the AI's
adaptive reasoning capabilities. This component helps the system recognize
when situations deviate from expected norms.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import numpy as np

logger = logging.getLogger(__name__)

@dataclass
class SurpriseEvent:
    """Represents a detected surprise or anomaly"""
    event_id: str
    timestamp: datetime
    description: str
    surprise_level: float  # 0.0 to 1.0
    confidence: float      # 0.0 to 1.0
    context: Dict[str, Any]
    handled: bool = False
    resolution: Optional[str] = None

class SurpriseDetector:
    """
    Surprise Detection System for anomaly and novelty recognition.
    
    This component monitors system inputs and outputs to identify unexpected
    patterns that may require special attention or adaptive responses.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.surprise_events: List[SurpriseEvent] = []
        self.pattern_history: List[Dict[str, Any]] = []
        self.baseline_patterns: Dict[str, Dict[str, Any]] = {}
        self.surprise_threshold = self.config.get("surprise_threshold", 0.7)
        self.confidence_threshold = self.config.get("confidence_threshold", 0.8)
        self.max_history = self.config.get("max_history", 1000)
        self.max_events = self.config.get("max_events", 100)
        
        logger.info("Surprise Detection System initialized")
    
    def update_baseline(self, pattern_type: str, pattern_data: Dict[str, Any]) -> None:
        """
        Update baseline patterns for surprise detection.
        
        Args:
            pattern_type: Type of pattern being updated
            pattern_data: Pattern data including statistics
        """
        self.baseline_patterns[pattern_type] = pattern_data
        logger.debug(f"Updated baseline for pattern type: {pattern_type}")
    
    def detect_surprise(self, input_data: Dict[str, Any], 
                       context: Optional[Dict[str, Any]] = None) -> Optional[SurpriseEvent]:
        """
        Detect if input data represents a surprising or anomalous pattern.
        
        Args:
            input_data: Data to analyze for surprises
            context: Additional context for the analysis
            
        Returns:
            SurpriseEvent if surprise detected, None otherwise
        """
        # Add to pattern history
        self.pattern_history.append(input_data)
        self._trim_history()
        
        # Calculate surprise metrics
        surprise_metrics = self._calculate_surprise_metrics(input_data)
        
        # Check if this represents a surprise
        if self._is_surprising(surprise_metrics):
            # Create surprise event
            event_id = f"surprise_{int(datetime.now().timestamp() * 1000000)}"
            
            surprise_event = SurpriseEvent(
                event_id=event_id,
                timestamp=datetime.now(),
                description=self._generate_description(input_data, surprise_metrics),
                surprise_level=surprise_metrics.get("surprise_level", 0.5),
                confidence=surprise_metrics.get("confidence", 0.5),
                context=context or {}
            )
            
            self.surprise_events.append(surprise_event)
            self._trim_events()
            
            logger.info(f"Surprise detected: {surprise_event.description} "
                       f"(level: {surprise_event.surprise_level:.2f})")
            
            return surprise_event
        
        return None
    
    def _calculate_surprise_metrics(self, input_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Calculate surprise metrics for input data.
        
        Args:
            input_data: Data to analyze
            
        Returns:
            Dictionary of surprise metrics
        """
        metrics = {
            "surprise_level": 0.0,
            "confidence": 0.0,
            "novelty_score": 0.0,
            "anomaly_score": 0.0
        }
        
        # Calculate novelty score based on historical patterns
        novelty_score = self._calculate_novelty(input_data)
        
        # Calculate anomaly score based on baseline patterns
        anomaly_score = self._calculate_anomaly(input_data)
        
        # Combine scores
        surprise_level = max(novelty_score, anomaly_score)
        confidence = (novelty_score + anomaly_score) / 2.0
        
        metrics.update({
            "surprise_level": surprise_level,
            "confidence": confidence,
            "novelty_score": novelty_score,
            "anomaly_score": anomaly_score
        })
        
        return metrics
    
    def _calculate_novelty(self, input_data: Dict[str, Any]) -> float:
        """
        Calculate novelty score based on historical patterns.
        
        Args:
            input_data: Data to analyze for novelty
            
        Returns:
            Novelty score (0.0 to 1.0)
        """
        if not self.pattern_history:
            return 0.5  # Default if no history
        
        # Simple novelty calculation based on how different this is from recent patterns
        if len(self.pattern_history) < 5:
            return 0.3  # Low novelty if little history
        
        # Compare with recent patterns (last 10)
        recent_patterns = self.pattern_history[-10:]
        
        # Calculate average difference from recent patterns
        total_difference = 0.0
        count = 0
        
        for pattern in recent_patterns:
            difference = self._pattern_difference(input_data, pattern)
            total_difference += difference
            count += 1
        
        if count > 0:
            avg_difference = total_difference / count
            # Convert difference to novelty score (higher difference = higher novelty)
            novelty_score = min(1.0, avg_difference * 2.0)
            return novelty_score
        
        return 0.5
    
    def _calculate_anomaly(self, input_data: Dict[str, Any]) -> float:
        """
        Calculate anomaly score based on baseline patterns.
        
        Args:
            input_data: Data to analyze for anomalies
            
        Returns:
            Anomaly score (0.0 to 1.0)
        """
        if not self.baseline_patterns:
            return 0.3  # Default if no baselines
        
        # Calculate anomaly score for each baseline pattern type
        anomaly_scores = []
        
        for pattern_type, baseline in self.baseline_patterns.items():
            # Calculate statistical anomaly using z-score approach
            if "mean" in baseline and "std" in baseline:
                # For numerical data
                for key, value in input_data.items():
                    if isinstance(value, (int, float)) and key in baseline["mean"]:
                        mean_val = baseline["mean"][key]
                        std_val = baseline["std"][key]
                        
                        if std_val > 0:
                            z_score = abs(value - mean_val) / std_val
                            # Convert z-score to anomaly probability (simple sigmoid)
                            anomaly_prob = 1.0 / (1.0 + pow(2.71828, -(z_score - 2.0)))
                            anomaly_scores.append(anomaly_prob)
            
            # For categorical data, check if values are in expected set
            if "categories" in baseline:
                for key, value in input_data.items():
                    if key in baseline["categories"]:
                        expected_categories = baseline["categories"][key]
                        if value not in expected_categories:
                            anomaly_scores.append(0.8)  # High anomaly for unexpected category
        
        if anomaly_scores:
            # Return maximum anomaly score
            return max(anomaly_scores)
        
        return 0.2  # Default low anomaly if no specific checks
    
    def _pattern_difference(self, pattern1: Dict[str, Any], pattern2: Dict[str, Any]) -> float:
        """
        Calculate difference between two patterns.
        
        Args:
            pattern1: First pattern
            pattern2: Second pattern
            
        Returns:
            Difference score (0.0 to 1.0)
        """
        if not pattern1 or not pattern2:
            return 1.0
        
        # Calculate differences for numerical values
        numerical_diff = 0.0
        numerical_count = 0
        
        for key in set(pattern1.keys()) | set(pattern2.keys()):
            val1 = pattern1.get(key)
            val2 = pattern2.get(key)
            
            if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                if val1 != 0 or val2 != 0:
                    diff = abs(val1 - val2) / max(abs(val1), abs(val2), 1.0)
                    numerical_diff += diff
                    numerical_count += 1
        
        # Calculate differences for string values
        string_diff = 0.0
        string_count = 0
        
        for key in set(pattern1.keys()) | set(pattern2.keys()):
            val1 = pattern1.get(key)
            val2 = pattern2.get(key)
            
            if isinstance(val1, str) and isinstance(val2, str):
                # Simple string difference (could be enhanced with edit distance)
                if val1 != val2:
                    string_diff += 1.0
                string_count += 1
        
        # Combine differences
        total_diff = 0.0
        total_count = numerical_count + string_count
        
        if numerical_count > 0:
            total_diff += numerical_diff / numerical_count
        if string_count > 0:
            total_diff += string_diff / string_count
        if total_count > 0:
            total_diff /= (2.0 if numerical_count > 0 and string_count > 0 else 1.0)
        
        return min(1.0, total_diff)
    
    def _is_surprising(self, metrics: Dict[str, float]) -> bool:
        """
        Determine if metrics indicate a surprise.
        
        Args:
            metrics: Surprise metrics
            
        Returns:
            True if surprising, False otherwise
        """
        surprise_level = metrics.get("surprise_level", 0.0)
        confidence = metrics.get("confidence", 0.0)
        
        return (surprise_level >= self.surprise_threshold and 
                confidence >= self.confidence_threshold)
    
    def _generate_description(self, input_data: Dict[str, Any], 
                            metrics: Dict[str, float]) -> str:
        """
        Generate a description for a surprise event.
        
        Args:
            input_data: Input data that caused the surprise
            metrics: Surprise metrics
            
        Returns:
            Description string
        """
        surprise_level = metrics.get("surprise_level", 0.0)
        novelty_score = metrics.get("novelty_score", 0.0)
        anomaly_score = metrics.get("anomaly_score", 0.0)
        
        if novelty_score > anomaly_score:
            return f"Novel pattern detected (novelty: {novelty_score:.2f})"
        else:
            return f"Anomalous pattern detected (anomaly: {anomaly_score:.2f})"
    
    def mark_handled(self, event_id: str, resolution: str) -> bool:
        """
        Mark a surprise event as handled.
        
        Args:
            event_id: ID of the event to mark as handled
            resolution: Description of how it was handled
            
        Returns:
            True if event was found and marked, False otherwise
        """
        for event in self.surprise_events:
            if event.event_id == event_id:
                event.handled = True
                event.resolution = resolution
                logger.info(f"Surprise event {event_id} marked as handled")
                return True
        
        return False
    
    def get_unhandled_surprises(self) -> List[SurpriseEvent]:
        """
        Get all unhandled surprise events.
        
        Returns:
            List of unhandled surprise events
        """
        return [event for event in self.surprise_events if not event.handled]
    
    def get_surprise_history(self, limit: Optional[int] = None) -> List[SurpriseEvent]:
        """
        Get surprise event history.
        
        Args:
            limit: Maximum number of events to return
            
        Returns:
            List of surprise events
        """
        if limit:
            return self.surprise_events[-limit:]
        return self.surprise_events.copy()
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about surprise detection.
        
        Returns:
            Dictionary with statistics
        """
        total_events = len(self.surprise_events)
        handled_events = sum(1 for event in self.surprise_events if event.handled)
        
        if total_events > 0:
            handling_rate = handled_events / total_events
        else:
            handling_rate = 0.0
        
        # Calculate average surprise level
        if self.surprise_events:
            avg_surprise = sum(event.surprise_level for event in self.surprise_events) / len(self.surprise_events)
            avg_confidence = sum(event.confidence for event in self.surprise_events) / len(self.surprise_events)
        else:
            avg_surprise = 0.0
            avg_confidence = 0.0
        
        return {
            "total_surprises": total_events,
            "handled_surprises": handled_events,
            "handling_rate": handling_rate,
            "average_surprise_level": avg_surprise,
            "average_confidence": avg_confidence,
            "current_history_size": len(self.pattern_history),
            "max_history": self.max_history,
            "surprise_threshold": self.surprise_threshold,
            "confidence_threshold": self.confidence_threshold
        }
    
    def _trim_history(self) -> None:
        """Trim pattern history to maximum size"""
        if len(self.pattern_history) > self.max_history:
            self.pattern_history = self.pattern_history[-self.max_history:]
    
    def _trim_events(self) -> None:
        """Trim surprise events to maximum size"""
        if len(self.surprise_events) > self.max_events:
            self.surprise_events = self.surprise_events[-self.max_events:]
    
    def clear_history(self) -> None:
        """Clear pattern history"""
        self.pattern_history.clear()
        logger.debug("Pattern history cleared")
    
    def clear_events(self) -> None:
        """Clear surprise events"""
        self.surprise_events.clear()
        logger.debug("Surprise events cleared")

def create_surprise_detector(config: Optional[Dict[str, Any]] = None) -> SurpriseDetector:
    """Factory function to create a surprise detector"""
    return SurpriseDetector(config)

# Example usage
if __name__ == "__main__":
    # Create surprise detector
    detector = SurpriseDetector({
        "surprise_threshold": 0.7,
        "confidence_threshold": 0.8
    })
    
    # Set some baseline patterns
    detector.update_baseline("user_behavior", {
        "mean": {"response_time": 2.5, "requests_per_minute": 10},
        "std": {"response_time": 1.0, "requests_per_minute": 3},
        "categories": {"user_type": ["regular", "premium"]}
    })
    
    # Detect some patterns
    normal_pattern = {"response_time": 2.3, "requests_per_minute": 9, "user_type": "regular"}
    surprise = detector.detect_surprise(normal_pattern)
    print(f"Normal pattern surprise: {surprise}")
    
    anomalous_pattern = {"response_time": 15.0, "requests_per_minute": 100, "user_type": "unknown"}
    surprise = detector.detect_surprise(anomalous_pattern)
    if surprise:
        print(f"Anomalous pattern detected: {surprise.description} (level: {surprise.surprise_level:.2f})")
    
    # Get statistics
    stats = detector.get_statistics()
    print("Surprise detection statistics:", stats)