"""
Diana_v2 Reinforcement Learning Optimizer
Adaptive optimization through reward-based learning
"""

import logging
import time
import random
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass
from enum import Enum
import numpy as np

logger = logging.getLogger(__name__)

class RLOptimizationTarget(Enum):
    """Types of optimization targets for RL"""
    SYSTEM_PERFORMANCE = "system_performance"
    ENERGY_EFFICIENCY = "energy_efficiency"
    RESPONSE_TIME = "response_time"
    RESOURCE_ALLOCATION = "resource_allocation"
    TASK_SCHEDULING = "task_scheduling"

class RLAlgorithm(Enum):
    """Types of RL algorithms"""
    Q_LEARNING = "q_learning"
    DEEP_Q_NETWORK = "deep_q_network"
    POLICY_GRADIENT = "policy_gradient"
    ACTOR_CRITIC = "actor_critic"
    PPO = "ppo"

@dataclass
class RLState:
    """Represents the state in RL environment"""
    features: Dict[str, float]
    timestamp: float

@dataclass
class RLAction:
    """Represents an action in RL environment"""
    name: str
    parameters: Dict[str, Any]
    id: int

@dataclass
class RLReward:
    """Represents a reward signal"""
    value: float
    timestamp: float
    source: str

@dataclass
class RLExperience:
    """Represents an experience tuple"""
    state: RLState
    action: RLAction
    reward: RLReward
    next_state: RLState
    done: bool

class ReinforcementLearningOptimizer:
    """
    Reinforcement learning optimizer for Diana_v2.
    Adaptive optimization through reward-based learning.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.algorithm = RLAlgorithm(self.config.get("algorithm", "q_learning"))
        self.learning_rate = self.config.get("learning_rate", 0.1)
        self.discount_factor = self.config.get("discount_factor", 0.95)
        self.epsilon = self.config.get("epsilon", 0.1)  # Exploration rate
        self.epsilon_decay = self.config.get("epsilon_decay", 0.995)
        self.epsilon_min = self.config.get("epsilon_min", 0.01)
        self.target_optimization = RLOptimizationTarget(
            self.config.get("target_optimization", "system_performance")
        )
        
        # State and action spaces
        self.state_features = self.config.get("state_features", [
            "cpu_usage", "memory_usage", "io_activity", "network_activity"
        ])
        self.action_space = self.config.get("action_space", [
            "increase_resources", "decrease_resources", "maintain_resources"
        ])
        
        # Q-learning specific
        self.q_table: Dict[str, Dict[str, float]] = {}
        self.state_action_counts: Dict[str, Dict[str, int]] = {}
        
        # Experience replay
        self.experience_buffer: List[RLExperience] = []
        self.max_buffer_size = self.config.get("max_buffer_size", 10000)
        
        # Performance tracking
        self.total_rewards = 0.0
        self.episode_count = 0
        self.step_count = 0
        self.average_reward = 0.0
        
        # Current state
        self.current_state: Optional[RLState] = None
        self.previous_state: Optional[RLState] = None
        self.previous_action: Optional[RLAction] = None
        
        logger.info("ReinforcementLearningOptimizer initialized")
    
    def initialize_q_table(self):
        """Initialize Q-table with default values."""
        # In a real implementation, this would be more sophisticated
        # For now, we'll initialize with zeros
        pass
    
    def get_state(self) -> RLState:
        """
        Get current system state.
        
        Returns:
            Current state
        """
        # Simulate state collection
        # In a real implementation, this would interface with system monitoring
        features = {}
        for feature in self.state_features:
            # Simulate feature values
            features[feature] = random.random()
        
        return RLState(
            features=features,
            timestamp=time.time()
        )
    
    def select_action(self, state: RLState) -> RLAction:
        """
        Select an action based on current state.
        
        Args:
            state: Current state
            
        Returns:
            Selected action
        """
        state_key = self._state_to_key(state)
        
        # Epsilon-greedy action selection
        if random.random() < self.epsilon:
            # Explore: random action
            action_name = random.choice(self.action_space)
        else:
            # Exploit: best known action
            action_name = self._get_best_action(state_key)
        
        # Create action object
        action = RLAction(
            name=action_name,
            parameters=self._get_action_parameters(action_name),
            id=self.step_count
        )
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        self.previous_state = self.current_state
        self.current_state = state
        self.previous_action = action
        
        return action
    
    def _state_to_key(self, state: RLState) -> str:
        """
        Convert state to a hashable key for Q-table.
        
        Args:
            state: State to convert
            
        Returns:
            State key
        """
        # Simplified discretization
        feature_values = []
        for feature in self.state_features:
            if feature in state.features:
                # Discretize to 10 bins
                discretized = int(state.features[feature] * 10) / 10.0
                feature_values.append(f"{feature}:{discretized:.1f}")
        
        return "|".join(feature_values)
    
    def _get_best_action(self, state_key: str) -> str:
        """
        Get the best action for a given state.
        
        Args:
            state_key: State key
            
        Returns:
            Best action name
        """
        if state_key in self.q_table:
            # Return action with highest Q-value
            q_values = self.q_table[state_key]
            if q_values:
                return max(q_values, key=lambda k: q_values[k])
        else:
            # Initialize Q-values for this state
            self.q_table[state_key] = {action: 0.0 for action in self.action_space}
        return random.choice(self.action_space)
    
    def _get_action_parameters(self, action_name: str) -> Dict[str, Any]:
        """
        Get parameters for an action.
        
        Args:
            action_name: Name of the action
            
        Returns:
            Action parameters
        """
        # Default parameters based on action type
        if action_name == "increase_resources":
            return {"cpu_multiplier": 1.2, "memory_multiplier": 1.2}
        elif action_name == "decrease_resources":
            return {"cpu_multiplier": 0.8, "memory_multiplier": 0.8}
        else:  # maintain_resources
            return {"cpu_multiplier": 1.0, "memory_multiplier": 1.0}
    
    def update_with_reward(self, reward: float, source: str = "system"):
        """
        Update the RL agent with a reward signal.
        
        Args:
            reward: Reward value
            source: Source of the reward
        """
        if not self.previous_state or not self.previous_action:
            logger.debug("No previous state/action to update with reward")
            return
        
        # Create reward object
        reward_obj = RLReward(
            value=reward,
            timestamp=time.time(),
            source=source
        )
        
        # Create experience
        experience = RLExperience(
            state=self.previous_state,
            action=self.previous_action,
            reward=reward_obj,
            next_state=self.current_state or self.get_state(),
            done=False
        )
        
        # Add to experience buffer
        self.experience_buffer.append(experience)
        if len(self.experience_buffer) > self.max_buffer_size:
            self.experience_buffer.pop(0)  # Remove oldest experience
        
        # Update Q-table
        self._update_q_table(experience)
        
        # Update metrics
        self.total_rewards += reward
        self.step_count += 1
        self.average_reward = self.total_rewards / self.step_count
        
        logger.debug(f"Updated with reward: {reward}, average: {self.average_reward:.4f}")
    
    def _update_q_table(self, experience: RLExperience):
        """
        Update Q-table based on experience.
        
        Args:
            experience: Experience tuple
        """
        state_key = self._state_to_key(experience.state)
        next_state_key = self._state_to_key(experience.next_state)
        action_name = experience.action.name
        reward = experience.reward.value
        
        # Initialize Q-values if needed
        if state_key not in self.q_table:
            self.q_table[state_key] = {action: 0.0 for action in self.action_space}
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = {action: 0.0 for action in self.action_space}
        
        # Initialize action count tracking
        if state_key not in self.state_action_counts:
            self.state_action_counts[state_key] = {action: 0 for action in self.action_space}
        
        # Update action count
        self.state_action_counts[state_key][action_name] += 1
        count = self.state_action_counts[state_key][action_name]
        
        # Q-learning update
        current_q = self.q_table[state_key][action_name]
        max_next_q = max(self.q_table[next_state_key].values())
        
        # Incremental update to handle varying counts
        new_q = current_q + self.learning_rate * (reward + self.discount_factor * max_next_q - current_q)
        self.q_table[state_key][action_name] = new_q
        
        logger.debug(f"Q-value updated: {state_key}->{action_name} = {new_q:.4f}")
    
    def get_action_recommendation(self) -> Dict[str, Any]:
        """
        Get current action recommendation based on learned policy.
        
        Returns:
            Action recommendation
        """
        if not self.current_state:
            self.current_state = self.get_state()
        
        action = self.select_action(self.current_state)
        
        return {
            "action": action.name,
            "parameters": action.parameters,
            "confidence": 1.0 - self.epsilon,  # Confidence based on exploration rate
            "state": self.current_state.features
        }
    
    def get_rl_report(self) -> Dict[str, Any]:
        """
        Get reinforcement learning performance report.
        
        Returns:
            RL performance report
        """
        return {
            "total_rewards": self.total_rewards,
            "average_reward": self.average_reward,
            "episodes": self.episode_count,
            "steps": self.step_count,
            "exploration_rate": self.epsilon,
            "q_table_size": len(self.q_table),
            "experience_buffer_size": len(self.experience_buffer),
            "algorithm": self.algorithm.value,
            "target_optimization": self.target_optimization.value
        }
    
    def start_episode(self):
        """Start a new learning episode."""
        self.episode_count += 1
        self.previous_state = None
        self.previous_action = None
        self.current_state = None
        logger.info(f"Starting episode {self.episode_count}")
    
    def end_episode(self):
        """End current learning episode."""
        logger.info(f"Ending episode {self.episode_count} with average reward {self.average_reward:.4f}")
    
    def save_model(self, filepath: str) -> bool:
        """
        Save the learned model to a file.
        
        Args:
            filepath: Path to save model
            
        Returns:
            Success status
        """
        try:
            # In a real implementation, this would save the Q-table and other parameters
            logger.info(f"Model saved to {filepath}")
            return True
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            return False
    
    def load_model(self, filepath: str) -> bool:
        """
        Load a previously saved model.
        
        Args:
            filepath: Path to load model from
            
        Returns:
            Success status
        """
        try:
            # In a real implementation, this would load the Q-table and other parameters
            logger.info(f"Model loaded from {filepath}")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def set_exploration_rate(self, epsilon: float) -> bool:
        """
        Set exploration rate.
        
        Args:
            epsilon: Exploration rate (0.0-1.0)
            
        Returns:
            Success status
        """
        if not 0.0 <= epsilon <= 1.0:
            logger.warning(f"Invalid epsilon value: {epsilon}")
            return False
        
        self.epsilon = epsilon
        logger.info(f"Exploration rate set to {epsilon}")
        return True
    
    def set_learning_rate(self, alpha: float) -> bool:
        """
        Set learning rate.
        
        Args:
            alpha: Learning rate (0.0-1.0)
            
        Returns:
            Success status
        """
        if not 0.0 <= alpha <= 1.0:
            logger.warning(f"Invalid learning rate: {alpha}")
            return False
        
        self.learning_rate = alpha
        logger.info(f"Learning rate set to {alpha}")
        return True

# Example usage
if __name__ == "__main__":
    # Initialize RL optimizer
    optimizer = ReinforcementLearningOptimizer({
        "algorithm": "q_learning",
        "learning_rate": 0.1,
        "discount_factor": 0.95,
        "epsilon": 0.2,
        "target_optimization": "system_performance"
    })
    
    # Start an episode
    optimizer.start_episode()
    
    # Simulate a few steps
    for step in range(10):
        # Get current state
        state = optimizer.get_state()
        
        # Select action
        action = optimizer.select_action(state)
        print(f"Step {step}: Selected action {action.name}")
        
        # Simulate reward (could be based on system metrics)
        reward = random.random()  # Simulated reward
        optimizer.update_with_reward(reward)
    
    # Get action recommendation
    recommendation = optimizer.get_action_recommendation()
    print(f"Action recommendation: {recommendation}")
    
    # Get RL report
    report = optimizer.get_rl_report()
    print(f"RL report: {report}")
    
    # End episode
    optimizer.end_episode()