"""
Diana v2 Rollback Engine

Transaction rollback and recovery system with isolated architecture.
Provides checkpoint management, rollback capabilities, and state recovery.

Key Features:
- Checkpoint creation and management
- Atomic rollback operations
- State versioning
- Recovery point management
- Transaction isolation
- Rollback history tracking
"""

import json
import time
import uuid
import logging
import threading
import copy
from datetime import datetime
from typing import Dict, List, Any, Optional, Callable, Union
from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path


logger = logging.getLogger(__name__)


class CheckpointType(Enum):
    """Types of checkpoints."""
    MANUAL = "manual"
    AUTOMATIC = "automatic"
    SYSTEM = "system"
    RECOVERY = "recovery"


class RollbackStatus(Enum):
    """Rollback operation status."""
    SUCCESS = "success"
    FAILED = "failed"
    PARTIAL = "partial"
    IN_PROGRESS = "in_progress"


@dataclass
class Checkpoint:
    """Represents a system checkpoint."""
    checkpoint_id: str
    checkpoint_type: CheckpointType
    timestamp: float
    description: str
    state_data: Dict[str, Any]
    metadata: Dict[str, Any]
    size_bytes: int
    created_by: str
    tags: List[str]
    dependencies: List[str]
    rollback_safe: bool = True


@dataclass
class RollbackOperation:
    """Represents a rollback operation."""
    operation_id: str
    checkpoint_id: str
    initiated_by: str
    timestamp: float
    status: RollbackStatus
    affected_components: List[str]
    rollback_data: Dict[str, Any]
    error_info: Optional[Dict[str, Any]]
    duration: Optional[float]
    recovery_points: List[str]


class RollbackEngine:
    """
    Isolated transaction rollback and recovery system.
    
    Manages system checkpoints, provides rollback capabilities,
    and ensures system state consistency during recovery operations.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize rollback engine.
        
        Args:
            config (Dict, optional): Configuration parameters
        """
        self.config = config or {}
        
        # Checkpoint storage
        self.checkpoints: Dict[str, Checkpoint] = {}
        self.rollback_history: List[RollbackOperation] = []
        self.recovery_points: Dict[str, str] = {}  # component -> checkpoint_id
        
        # Configuration
        self.enable_automatic_rollback = self.config.get("enable_automatic_rollback", True)
        self.checkpoint_interval = self.config.get("checkpoint_interval", 300)
        self.max_rollback_depth = self.config.get("max_rollback_depth", 10)
        self.rollback_timeout = self.config.get("rollback_timeout", 60)
        self.preserve_critical_data = self.config.get("preserve_critical_data", True)
        
        # State management
        self.lock = threading.RLock()
        self.checkpoint_thread = None
        self.monitoring_active = False
        
        # Statistics
        self.stats = {
            "checkpoints_created": 0,
            "rollbacks_performed": 0,
            "successful_rollbacks": 0,
            "failed_rollbacks": 0,
            "storage_used_bytes": 0,
            "average_rollback_time": 0.0
        }
        
        # Start automatic checkpointing
        if self.enable_automatic_rollback:
            self._start_checkpoint_monitoring()
        
        logger.info("RollbackEngine initialized")
    
    def create_checkpoint(self, description: str,
                         state_data: Dict[str, Any],
                         checkpoint_type: CheckpointType = CheckpointType.MANUAL,
                         created_by: str = "system",
                         tags: Optional[List[str]] = None,
                         dependencies: Optional[List[str]] = None) -> str:
        """
        Create a system checkpoint.
        
        Args:
            description (str): Checkpoint description
            state_data (Dict): System state data
            checkpoint_type (CheckpointType): Type of checkpoint
            created_by (str): Creator identifier
            tags (List[str], optional): Checkpoint tags
            dependencies (List[str], optional): Checkpoint dependencies
            
        Returns:
            str: Checkpoint ID
        """
        with self.lock:
            checkpoint_id = str(uuid.uuid4())
            
            # Deep copy state data to prevent modifications
            state_copy = copy.deepcopy(state_data)
            
            checkpoint = Checkpoint(
                checkpoint_id=checkpoint_id,
                checkpoint_type=checkpoint_type,
                timestamp=time.time(),
                description=description,
                state_data=state_copy,
                metadata={
                    "created_by": created_by,
                    "system_time": datetime.now().isoformat(),
                    "checkpoint_count": len(self.checkpoints)
                },
                size_bytes=len(json.dumps(state_copy).encode('utf-8')),
                created_by=created_by,
                tags=tags or [],
                dependencies=dependencies or [],
                rollback_safe=True
            )
            
            self.checkpoints[checkpoint_id] = checkpoint
            
            # Update statistics
            self.stats["checkpoints_created"] += 1
            self.stats["storage_used_bytes"] += checkpoint.size_bytes
            
            # Cleanup old checkpoints if needed
            self._cleanup_old_checkpoints()
            
            logger.info(f"Checkpoint created: {checkpoint_id} ({description})")
            
            return checkpoint_id
    
    def rollback(self, checkpoint_id: str,
                initiated_by: str = "system",
                affected_components: Optional[List[str]] = None,
                preserve_data: Optional[List[str]] = None) -> str:
        """
        Perform rollback to a checkpoint.
        
        Args:
            checkpoint_id (str): Target checkpoint ID
            initiated_by (str): Rollback initiator
            affected_components (List[str], optional): Components to rollback
            preserve_data (List[str], optional): Data to preserve during rollback
            
        Returns:
            str: Rollback operation ID
        """
        with self.lock:
            if checkpoint_id not in self.checkpoints:
                raise ValueError(f"Checkpoint not found: {checkpoint_id}")
            
            checkpoint = self.checkpoints[checkpoint_id]
            operation_id = str(uuid.uuid4())
            
            rollback_op = RollbackOperation(
                operation_id=operation_id,
                checkpoint_id=checkpoint_id,
                initiated_by=initiated_by,
                timestamp=time.time(),
                status=RollbackStatus.IN_PROGRESS,
                affected_components=affected_components or [],
                rollback_data={},
                error_info=None,
                duration=None,
                recovery_points=[]
            )
            
            # Initialize start_time for duration calculation
            start_time = time.time()
            
            try:
                # Perform rollback operation
                rollback_result = self._perform_rollback(
                    checkpoint, 
                    affected_components, 
                    preserve_data
                )
                
                rollback_op.rollback_data = rollback_result
                rollback_op.status = RollbackStatus.SUCCESS
                rollback_op.duration = time.time() - start_time
                
                self.stats["rollbacks_performed"] += 1
                self.stats["successful_rollbacks"] += 1
                
                # Update average rollback time
                if self.stats["rollbacks_performed"] > 0:
                    current_avg = self.stats.get("average_rollback_time", 0.0)
                    self.stats["average_rollback_time"] = (
                        (current_avg * (self.stats["rollbacks_performed"] - 1) + rollback_op.duration) / 
                        self.stats["rollbacks_performed"]
                    )
                
                logger.info(f"Rollback successful: {operation_id} -> {checkpoint_id}")
                
            except Exception as e:
                rollback_op.status = RollbackStatus.FAILED
                rollback_op.error_info = {
                    "error": str(e),
                    "timestamp": time.time()
                }
                rollback_op.duration = time.time() - start_time
                
                self.stats["failed_rollbacks"] += 1
                
                logger.error(f"Rollback failed: {operation_id}: {e}")
                
            finally:
                self.rollback_history.append(rollback_op)
                
                # Keep only recent history
                if len(self.rollback_history) > 100:
                    self.rollback_history = self.rollback_history[-50:]
            
            return operation_id
    
    def commit(self, checkpoint_id: str) -> bool:
        """
        Commit a checkpoint, making it permanent.
        
        Args:
            checkpoint_id (str): Checkpoint ID to commit
            
        Returns:
            bool: True if successfully committed
        """
        with self.lock:
            if checkpoint_id not in self.checkpoints:
                logger.error(f"Cannot commit - checkpoint not found: {checkpoint_id}")
                return False
            
            checkpoint = self.checkpoints[checkpoint_id]
            
            # Mark checkpoint as committed (permanent)
            checkpoint.metadata["committed"] = True
            checkpoint.metadata["commit_timestamp"] = time.time()
            checkpoint.tags.append("committed")
            
            logger.info(f"Checkpoint committed: {checkpoint_id}")
            return True
    
    def get_history(self, limit: Optional[int] = None, 
                   filter_by: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Get rollback operation history.
        
        Args:
            limit (int, optional): Maximum number of history entries to return
            filter_by (Dict, optional): Filter criteria for history entries
            
        Returns:
            List[Dict]: History of rollback operations
        """
        with self.lock:
            history = []
            
            for operation in self.rollback_history:
                # Apply filters if specified
                if filter_by:
                    skip_entry = False
                    for key, value in filter_by.items():
                        if hasattr(operation, key):
                            if getattr(operation, key) != value:
                                skip_entry = True
                                break
                    if skip_entry:
                        continue
                
                # Convert operation to dictionary
                history_entry = {
                    "operation_id": operation.operation_id,
                    "checkpoint_id": operation.checkpoint_id,
                    "initiated_by": operation.initiated_by,
                    "timestamp": operation.timestamp,
                    "status": operation.status.value,
                    "affected_components": operation.affected_components,
                    "duration": operation.duration,
                    "error_info": operation.error_info
                }
                
                history.append(history_entry)
            
            # Sort by timestamp (most recent first)
            history.sort(key=lambda x: x["timestamp"], reverse=True)
            
            # Apply limit if specified
            if limit:
                history = history[:limit]
            
            return history
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        Get rollback system status.
        
        Returns:
            Dict: System status
        """
        with self.lock:
            total_size = sum(cp.size_bytes for cp in self.checkpoints.values())
            rollback_safe_count = sum(1 for cp in self.checkpoints.values() if cp.rollback_safe)
            committed_count = sum(1 for cp in self.checkpoints.values() 
                                if cp.metadata.get("committed", False))
            
            recent_rollbacks = [
                op for op in self.rollback_history 
                if time.time() - op.timestamp < 3600
            ]
            
            return {
                "total_checkpoints": len(self.checkpoints),
                "rollback_safe_checkpoints": rollback_safe_count,
                "committed_checkpoints": committed_count,
                "total_storage_bytes": total_size,
                "recent_rollbacks": len(recent_rollbacks),
                "successful_rollback_rate": (
                    self.stats["successful_rollbacks"] / max(1, self.stats["rollbacks_performed"])
                ),
                "monitoring_active": self.monitoring_active,
                "statistics": self.stats.copy()
            }
    
    def shutdown(self):
        """Shutdown rollback engine."""
        logger.info("Shutting down RollbackEngine")
        
        self.monitoring_active = False
        
        if self.checkpoint_thread and self.checkpoint_thread.is_alive():
            self.checkpoint_thread.join(timeout=5.0)
        
        logger.info("RollbackEngine shutdown complete")
    
    # Private methods
    
    def _start_checkpoint_monitoring(self):
        """Start automatic checkpoint monitoring."""
        self.monitoring_active = True
        self.checkpoint_thread = threading.Thread(
            target=self._checkpoint_monitor,
            name="CheckpointMonitor",
            daemon=True
        )
        self.checkpoint_thread.start()
    
    def _checkpoint_monitor(self):
        """Monitor for automatic checkpoint creation."""
        last_checkpoint = time.time()
        
        while self.monitoring_active:
            try:
                current_time = time.time()
                
                # Create automatic checkpoint if interval passed
                if current_time - last_checkpoint >= self.checkpoint_interval:
                    self._create_automatic_checkpoint()
                    last_checkpoint = current_time
                
                time.sleep(30)  # Check every 30 seconds
                
            except Exception as e:
                logger.error(f"Checkpoint monitoring error: {e}")
                time.sleep(60)
    
    def _create_automatic_checkpoint(self):
        """Create automatic system checkpoint."""
        try:
            # Gather basic system state
            system_state = {
                "timestamp": time.time(),
                "checkpoint_count": len(self.checkpoints),
                "system_metrics": {
                    "memory_usage": 0.5,  # Placeholder
                    "cpu_usage": 0.3,     # Placeholder
                    "active_threads": 10   # Placeholder
                }
            }
            
            checkpoint_id = self.create_checkpoint(
                f"Automatic checkpoint - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                system_state,
                CheckpointType.AUTOMATIC,
                "automatic_system"
            )
            
            logger.debug(f"Automatic checkpoint created: {checkpoint_id}")
            
        except Exception as e:
            logger.error(f"Failed to create automatic checkpoint: {e}")
    
    def _perform_rollback(self, checkpoint: Checkpoint,
                         affected_components: Optional[List[str]],
                         preserve_data: Optional[List[str]]) -> Dict[str, Any]:
        """Perform the actual rollback operation."""
        rollback_result = {
            "restored_state": {},
            "preserved_data": {},
            "components_affected": affected_components or [],
            "rollback_timestamp": time.time()
        }
        
        # In a real implementation, this would:
        # 1. Validate rollback safety
        # 2. Backup current state
        # 3. Restore state from checkpoint
        # 4. Verify restoration
        # 5. Handle any conflicts or errors
        
        # For now, simulate rollback operation
        state_data = checkpoint.state_data
        
        if affected_components:
            # Rollback only specified components
            for component in affected_components:
                if component in state_data:
                    rollback_result["restored_state"][component] = state_data[component]
        else:
            # Full system rollback
            rollback_result["restored_state"] = copy.deepcopy(state_data)
        
        # Handle data preservation
        if preserve_data and self.preserve_critical_data:
            for data_key in preserve_data:
                rollback_result["preserved_data"][data_key] = f"preserved_{data_key}"
        
        return rollback_result
    
    def _cleanup_old_checkpoints(self):
        """Clean up old checkpoints based on retention policy."""
        if len(self.checkpoints) <= self.max_rollback_depth:
            return
        
        # Sort checkpoints by timestamp
        sorted_checkpoints = sorted(
            self.checkpoints.values(),
            key=lambda cp: cp.timestamp
        )
        
        # Keep only the most recent checkpoints
        checkpoints_to_remove = sorted_checkpoints[:-self.max_rollback_depth]
        
        for checkpoint in checkpoints_to_remove:
            # Don't remove if it has dependencies or is marked as critical
            if (not checkpoint.dependencies and 
                "critical" not in checkpoint.tags and
                checkpoint.rollback_safe):
                
                self.stats["storage_used_bytes"] -= checkpoint.size_bytes
                del self.checkpoints[checkpoint.checkpoint_id]
                
                logger.debug(f"Checkpoint cleaned up: {checkpoint.checkpoint_id}")