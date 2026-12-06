"""
Trust Score System for Diana v2 Security

Tracks data/source reliability over time to prevent manipulation and ensure
decision-making integrity. This component monitors the trustworthiness of
inputs and sources to maintain system security.
"""

import logging
import time
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from collections import defaultdict

logger = logging.getLogger(__name__)

@dataclass
class TrustRecord:
    """Represents trust information for a source"""
    source_id: str
    trust_score: float  # 0.0 to 1.0
    interaction_count: int
    last_interaction: datetime
    positive_interactions: int
    negative_interactions: int
    last_updated: datetime
    metadata: Dict[str, Any]

class TrustScoreSystem:
    """
    Trust Score System for monitoring source reliability.
    
    This component tracks the trustworthiness of data sources and inputs to
    prevent manipulation attempts and ensure decision-making integrity.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.trust_records: Dict[str, TrustRecord] = {}
        self.interaction_history: List[Dict[str, Any]] = []
        self.decay_rate = self.config.get("decay_rate", 0.01)  # Daily decay rate
        self.min_trust_score = self.config.get("min_trust_score", 0.1)
        self.max_history = self.config.get("max_history", 1000)
        self.default_trust_score = self.config.get("default_trust_score", 0.5)
        
        logger.info("Trust Score System initialized")
    
    def register_source(self, source_id: str, initial_trust: Optional[float] = None,
                       metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Register a new source in the trust system.
        
        Args:
            source_id: Unique identifier for the source
            initial_trust: Initial trust score (0.0 to 1.0)
            metadata: Additional metadata about the source
        """
        """
        Register a new source in the trust system.
        
        Args:
            source_id: Unique identifier for the source
            initial_trust: Initial trust score (0.0 to 1.0)
            metadata: Additional metadata about the source
        """
        if initial_trust is None:
            initial_trust = self.default_trust_score
            
        initial_trust = max(0.0, min(1.0, initial_trust))  # type: ignore
        
        trust_record = TrustRecord(
            source_id=source_id,
            trust_score=initial_trust,
            interaction_count=0,
            last_interaction=datetime.now(),
            positive_interactions=0,
            negative_interactions=0,
            last_updated=datetime.now(),
            metadata=metadata or {}
        )
        
        self.trust_records[source_id] = trust_record
        logger.debug(f"Registered source: {source_id} with initial trust {initial_trust}")
    
    def record_interaction(self, source_id: str, successful: bool, 
                          weight: float = 1.0, details: Optional[Dict[str, Any]] = None) -> float:
        """
        Record an interaction with a source and update trust score.
        
        Args:
            source_id: Source identifier
            successful: Whether the interaction was successful/positive
            weight: Weight of this interaction (0.0 to 1.0)
            details: Additional details about the interaction
            
        Returns:
            Updated trust score
        """
        # Ensure source is registered
        if source_id not in self.trust_records:
            self.register_source(source_id)
        
        record = self.trust_records[source_id]
        
        # Update interaction counts
        record.interaction_count += 1
        record.last_interaction = datetime.now()
        
        if successful:
            record.positive_interactions += 1
        else:
            record.negative_interactions += 1
        
        # Calculate trust adjustment
        if successful:
            # Positive interaction increases trust
            adjustment = weight * (1.0 - record.trust_score) * 0.1
        else:
            # Negative interaction decreases trust
            adjustment = -weight * record.trust_score * 0.1
        
        # Apply adjustment with bounds
        new_trust = max(self.min_trust_score, min(1.0, record.trust_score + adjustment))
        record.trust_score = new_trust
        record.last_updated = datetime.now()
        
        # Record in history
        interaction_record = {
            "timestamp": datetime.now().isoformat(),
            "source_id": source_id,
            "successful": successful,
            "weight": weight,
            "details": details or {},
            "new_trust_score": new_trust
        }
        
        self.interaction_history.append(interaction_record)
        
        # Trim history if necessary
        if len(self.interaction_history) > self.max_history:
            self.interaction_history = self.interaction_history[-self.max_history:]
        
        logger.debug(f"Recorded interaction for {source_id}: {'success' if successful else 'failure'}, "
                    f"new trust score: {new_trust}")
        
        return new_trust
    
    def get_trust_score(self, source_id: str) -> float:
        """
        Get the current trust score for a source.
        
        Args:
            source_id: Source identifier
            
        Returns:
            Current trust score (0.0 to 1.0)
        """
        if source_id not in self.trust_records:
            return self.default_trust_score
        
        # Apply time-based decay
        record = self.trust_records[source_id]
        self._apply_decay(record)
        
        return record.trust_score
    
    def _apply_decay(self, record: TrustRecord) -> None:
        """Apply time-based decay to a trust record"""
        now = datetime.now()
        days_since_update = (now - record.last_updated).days
        
        if days_since_update > 0:
            # Apply decay
            decay_factor = max(0.0, 1.0 - (self.decay_rate * days_since_update))
            record.trust_score = max(self.min_trust_score, record.trust_score * decay_factor)
            record.last_updated = now
    
    def is_trusted(self, source_id: str, threshold: Optional[float] = None) -> bool:
        """
        Check if a source is trusted above a threshold.
        
        Args:
            source_id: Source identifier
            threshold: Trust threshold (defaults to 0.5)
            
        Returns:
            True if source is trusted, False otherwise
        """
        if threshold is None:
            threshold = 0.5
            
        trust_score = self.get_trust_score(source_id)
        return trust_score >= threshold
    
    def get_trust_report(self, source_id: str) -> Dict[str, Any]:
        """
        Get a detailed trust report for a source.
        
        Args:
            source_id: Source identifier
            
        Returns:
            Dictionary with trust report details
        """
        if source_id not in self.trust_records:
            return {
                "source_id": source_id,
                "trust_score": self.default_trust_score,
                "status": "unknown",
                "message": "Source not registered"
            }
        
        record = self.trust_records[source_id]
        self._apply_decay(record)  # Ensure current score
        
        # Calculate success rate
        if record.interaction_count > 0:
            success_rate = record.positive_interactions / record.interaction_count
        else:
            success_rate = 0.0
        
        # Determine status
        if record.trust_score >= 0.8:
            status = "highly_trusted"
        elif record.trust_score >= 0.5:
            status = "trusted"
        elif record.trust_score >= 0.3:
            status = "suspicious"
        else:
            status = "untrusted"
        
        return {
            "source_id": record.source_id,
            "trust_score": record.trust_score,
            "status": status,
            "interaction_count": record.interaction_count,
            "positive_interactions": record.positive_interactions,
            "negative_interactions": record.negative_interactions,
            "success_rate": success_rate,
            "last_interaction": record.last_interaction.isoformat(),
            "metadata": record.metadata
        }
    
    def get_all_trust_scores(self) -> Dict[str, float]:
        """
        Get trust scores for all registered sources.
        
        Returns:
            Dictionary mapping source IDs to trust scores
        """
        scores = {}
        for source_id in self.trust_records:
            scores[source_id] = self.get_trust_score(source_id)
        return scores
    
    def update_metadata(self, source_id: str, metadata: Dict[str, Any]) -> None:
        """
        Update metadata for a source.
        
        Args:
            source_id: Source identifier
            metadata: New metadata to merge with existing
        """
        if source_id in self.trust_records:
            self.trust_records[source_id].metadata.update(metadata)
            logger.debug(f"Updated metadata for {source_id}")
    
    def remove_source(self, source_id: str) -> bool:
        """
        Remove a source from the trust system.
        
        Args:
            source_id: Source identifier
            
        Returns:
            True if source was removed, False if not found
        """
        if source_id in self.trust_records:
            del self.trust_records[source_id]
            logger.debug(f"Removed source: {source_id}")
            return True
        return False
    
    def reset_trust_score(self, source_id: str, new_score: Optional[float] = None) -> bool:
        """
        Reset the trust score for a source.
        
        Args:
            source_id: Source identifier
            new_score: New trust score (defaults to default_trust_score)
            
        Returns:
            True if reset successful, False if source not found
        """
        if source_id not in self.trust_records:
            return False
            
        if new_score is None:
            new_score = self.default_trust_score
            
        record = self.trust_records[source_id]
        record.trust_score = max(0.0, min(1.0, new_score))  # type: ignore
        record.interaction_count = 0
        record.positive_interactions = 0
        record.negative_interactions = 0
        record.last_updated = datetime.now()
        
        logger.debug(f"Reset trust score for {source_id} to {new_score}")
        return True
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the trust system"""
        total_sources = len(self.trust_records)
        
        if total_sources > 0:
            avg_trust = sum(self.get_trust_score(sid) for sid in self.trust_records) / total_sources
            trusted_sources = sum(1 for sid in self.trust_records 
                                if self.is_trusted(sid)) / total_sources
        else:
            avg_trust = 0.0
            trusted_sources = 0.0
        
        return {
            "total_sources": total_sources,
            "average_trust_score": avg_trust,
            "percentage_trusted_sources": trusted_sources,
            "total_interactions": len(self.interaction_history),
            "decay_rate": self.decay_rate,
            "min_trust_score": self.min_trust_score
        }

def create_trust_score_system(config: Optional[Dict[str, Any]] = None) -> TrustScoreSystem:
    """Factory function to create a trust score system"""
    return TrustScoreSystem(config)

# Example usage
if __name__ == "__main__":
    # Create trust system
    trust_system = TrustScoreSystem({
        "decay_rate": 0.01,
        "min_trust_score": 0.1,
        "default_trust_score": 0.7
    })
    
    # Register some sources
    trust_system.register_source("user_input", 0.9, {"type": "user"})
    trust_system.register_source("api_source", 0.6, {"type": "external_api"})
    
    # Record interactions
    trust_system.record_interaction("user_input", True, 1.0, {"action": "valid_command"})
    trust_system.record_interaction("api_source", False, 0.8, {"error": "invalid_response"})
    
    # Check trust scores
    user_trust = trust_system.get_trust_score("user_input")
    api_trust = trust_system.get_trust_score("api_source")
    
    print(f"User input trust score: {user_trust}")
    print(f"API source trust score: {api_trust}")
    
    # Get trust report
    report = trust_system.get_trust_report("api_source")
    print("API source trust report:", report)
    
    # Get statistics
    stats = trust_system.get_statistics()
    print("Trust system statistics:", stats)