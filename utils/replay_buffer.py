"""
Replay Buffer Implementations for Deep RL

This module provides various replay buffer implementations for experience replay
in deep reinforcement learning algorithms like DQN and its variants.

Author: Dinesh Saggurthi
"""

import numpy as np
import torch
import random
from collections import deque, namedtuple
from typing import Tuple, List, Optional, Any, Union
import pickle
import os


# Named tuple for storing transitions
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'done'))


class ReplayBuffer:
    """
    Standard uniform replay buffer for DQN-style algorithms.
    """
    
    def __init__(self, capacity: int, seed: Optional[int] = None):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
            seed: Random seed for reproducibility
        """
        self.capacity = capacity
        self.memory = deque(maxlen=capacity)
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def push(self, state: Any, action: int, next_state: Any, reward: float, done: bool) -> None:
        """
        Store a transition in the buffer.
        
        Args:
            state: Current state
            action: Action taken
            next_state: Next state
            reward: Reward received
            done: Whether episode ended
        """
        self.memory.append(Transition(state, action, next_state, reward, done))
    
    def sample(self, batch_size: int) -> List[Transition]:
        """
        Sample a batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            List of sampled transitions
        """
        return random.sample(self.memory, batch_size)
    
    def __len__(self) -> int:
        """Return current size of the buffer."""
        return len(self.memory)
    
    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough samples for training."""
        return len(self.memory) >= batch_size
    
    def clear(self) -> None:
        """Clear all stored transitions."""
        self.memory.clear()
    
    def save(self, filepath: str) -> None:
        """Save buffer to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(list(self.memory), f)
    
    def load(self, filepath: str) -> None:
        """Load buffer from disk."""
        with open(filepath, 'rb') as f:
            transitions = pickle.load(f)
            self.memory = deque(transitions, maxlen=self.capacity)


class PrioritizedReplayBuffer:
    """
    Prioritized replay buffer using sum tree for efficient sampling.
    Implements the prioritized experience replay from Schaul et al. (2016).
    """
    
    def __init__(
        self, 
        capacity: int, 
        alpha: float = 0.6, 
        beta: float = 0.4,
        beta_increment: float = 0.001,
        epsilon: float = 1e-6,
        seed: Optional[int] = None
    ):
        """
        Initialize prioritized replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta: Importance sampling exponent (0 = no correction, 1 = full correction)
            beta_increment: Amount to increment beta each step
            epsilon: Small constant to prevent zero priorities
            seed: Random seed for reproducibility
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = epsilon
        
        # Sum tree for efficient priority sampling
        self.tree = SumTree(capacity)
        self.max_priority = 1.0
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def push(self, state: Any, action: int, next_state: Any, reward: float, done: bool) -> None:
        """
        Store a transition with maximum priority.
        
        Args:
            state: Current state
            action: Action taken
            next_state: Next state
            reward: Reward received
            done: Whether episode ended
        """
        transition = Transition(state, action, next_state, reward, done)
        priority = self.max_priority ** self.alpha
        self.tree.add(priority, transition)
    
    def sample(self, batch_size: int) -> Tuple[List[Transition], np.ndarray, np.ndarray]:
        """
        Sample a batch of transitions with importance weights.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (transitions, indices, importance_weights)
        """
        transitions = []
        indices = []
        priorities = []
        
        # Sample from tree
        segment = self.tree.total() / batch_size
        
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            
            idx, priority, transition = self.tree.get(s)
            transitions.append(transition)
            indices.append(idx)
            priorities.append(priority)
        
        # Calculate importance weights
        priorities = np.array(priorities)
        sampling_probabilities = priorities / self.tree.total()
        importance_weights = (len(self.tree) * sampling_probabilities) ** (-self.beta)
        importance_weights /= importance_weights.max()  # Normalize
        
        # Increment beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return transitions, np.array(indices), importance_weights
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """
        Update priorities for sampled transitions.
        
        Args:
            indices: Indices of transitions to update
            priorities: New priorities (TD errors)
        """
        for idx, priority in zip(indices, priorities):
            priority = abs(priority) + self.epsilon
            priority = priority ** self.alpha
            self.tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)
    
    def __len__(self) -> int:
        """Return current size of the buffer."""
        return len(self.tree)
    
    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough samples for training."""
        return len(self.tree) >= batch_size


class SumTree:
    """
    Sum tree data structure for efficient priority sampling.
    """
    
    def __init__(self, capacity: int):
        """
        Initialize sum tree.
        
        Args:
            capacity: Maximum number of elements
        """
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)  # Sum tree
        self.data = np.zeros(capacity, dtype=object)  # Data storage
        self.write = 0  # Write pointer
        self.n_entries = 0  # Number of entries
    
    def _propagate(self, idx: int, change: float) -> None:
        """Propagate priority change up the tree."""
        parent = (idx - 1) // 2
        self.tree[parent] += change
        
        if parent != 0:
            self._propagate(parent, change)
    
    def _retrieve(self, idx: int, s: float) -> Tuple[int, float, Any]:
        """Retrieve data point based on priority sum."""
        left = 2 * idx + 1
        right = left + 1
        
        if left >= len(self.tree):
            return idx, self.tree[idx], self.data[idx - self.capacity + 1]
        
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])
    
    def total(self) -> float:
        """Return total priority sum."""
        return self.tree[0]
    
    def add(self, priority: float, data: Any) -> None:
        """Add new data point with given priority."""
        idx = self.write + self.capacity - 1
        
        self.data[self.write] = data
        self.update(idx, priority)
        
        self.write += 1
        if self.write >= self.capacity:
            self.write = 0
        
        if self.n_entries < self.capacity:
            self.n_entries += 1
    
    def update(self, idx: int, priority: float) -> None:
        """Update priority of existing data point."""
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)
    
    def get(self, s: float) -> Tuple[int, float, Any]:
        """Get data point based on priority sum."""
        return self._retrieve(0, s)
    
    def __len__(self) -> int:
        """Return current number of entries."""
        return self.n_entries


class RolloutBuffer:
    """
    Rollout buffer for on-policy algorithms like PPO.
    Stores complete trajectories for batch updates.
    """
    
    def __init__(self, capacity: int, state_dim: int, device: str = 'cpu'):
        """
        Initialize rollout buffer.
        
        Args:
            capacity: Maximum number of steps to store
            state_dim: Dimension of state space
            device: Device to store tensors on
        """
        self.capacity = capacity
        self.state_dim = state_dim
        self.device = device
        
        # Storage
        self.states = torch.zeros((capacity, state_dim), device=device)
        self.actions = torch.zeros(capacity, dtype=torch.long, device=device)
        self.log_probs = torch.zeros(capacity, device=device)
        self.rewards = torch.zeros(capacity, device=device)
        self.values = torch.zeros(capacity, device=device)
        self.dones = torch.zeros(capacity, dtype=torch.bool, device=device)
        
        self.ptr = 0
        self.size = 0
    
    def store(
        self, 
        state: torch.Tensor, 
        action: int, 
        log_prob: float, 
        reward: float, 
        value: float, 
        done: bool
    ) -> None:
        """
        Store a single step.
        
        Args:
            state: Current state
            action: Action taken
            log_prob: Log probability of action
            reward: Reward received
            value: Value estimate
            done: Whether episode ended
        """
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def get(self) -> Tuple[torch.Tensor, ...]:
        """
        Get all stored data and clear buffer.
        
        Returns:
            Tuple of tensors (states, actions, log_probs, rewards, values, dones)
        """
        # Get valid data
        valid_size = min(self.size, self.capacity)
        
        states = self.states[:valid_size]
        actions = self.actions[:valid_size]
        log_probs = self.log_probs[:valid_size]
        rewards = self.rewards[:valid_size]
        values = self.values[:valid_size]
        dones = self.dones[:valid_size]
        
        # Reset buffer
        self.ptr = 0
        self.size = 0
        
        return states, actions, log_probs, rewards, values, dones
    
    def compute_returns_and_advantages(
        self, 
        next_value: float, 
        gamma: float = 0.99, 
        gae_lambda: float = 0.95
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute returns and advantages using GAE.
        
        Args:
            next_value: Value of next state
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            
        Returns:
            Tuple of (returns, advantages)
        """
        valid_size = min(self.size, self.capacity)
        
        returns = torch.zeros(valid_size, device=self.device)
        advantages = torch.zeros(valid_size, device=self.device)
        
        # Compute returns
        last_return = next_value
        for t in reversed(range(valid_size)):
            if self.dones[t]:
                last_return = 0
            returns[t] = self.rewards[t] + gamma * last_return
            last_return = returns[t]
        
        # Compute advantages using GAE
        last_advantage = 0
        for t in reversed(range(valid_size)):
            if t == valid_size - 1:
                next_non_terminal = 1.0 - float(self.dones[t])
                next_value_t = next_value
            else:
                next_non_terminal = 1.0 - float(self.dones[t])
                next_value_t = self.values[t + 1]
            
            delta = self.rewards[t] + gamma * next_value_t * next_non_terminal - self.values[t]
            advantages[t] = last_advantage = delta + gamma * gae_lambda * next_non_terminal * last_advantage
        
        return returns, advantages
    
    def __len__(self) -> int:
        """Return current size of the buffer."""
        return self.size


class MultiAgentReplayBuffer:
    """
    Replay buffer for multi-agent environments.
    """
    
    def __init__(self, capacity: int, n_agents: int, seed: Optional[int] = None):
        """
        Initialize multi-agent replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
            n_agents: Number of agents
            seed: Random seed for reproducibility
        """
        self.capacity = capacity
        self.n_agents = n_agents
        self.memory = deque(maxlen=capacity)
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def push(
        self, 
        states: List[Any], 
        actions: List[int], 
        next_states: List[Any], 
        rewards: List[float], 
        dones: List[bool]
    ) -> None:
        """
        Store a multi-agent transition.
        
        Args:
            states: List of agent states
            actions: List of agent actions
            next_states: List of agent next states
            rewards: List of agent rewards
            dones: List of agent done flags
        """
        transition = {
            'states': states,
            'actions': actions,
            'next_states': next_states,
            'rewards': rewards,
            'dones': dones
        }
        self.memory.append(transition)
    
    def sample(self, batch_size: int) -> Dict[str, List]:
        """
        Sample a batch of multi-agent transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Dictionary of batched transitions
        """
        transitions = random.sample(self.memory, batch_size)
        
        batch = {
            'states': [[] for _ in range(self.n_agents)],
            'actions': [[] for _ in range(self.n_agents)],
            'next_states': [[] for _ in range(self.n_agents)],
            'rewards': [[] for _ in range(self.n_agents)],
            'dones': [[] for _ in range(self.n_agents)]
        }
        
        for transition in transitions:
            for agent_id in range(self.n_agents):
                batch['states'][agent_id].append(transition['states'][agent_id])
                batch['actions'][agent_id].append(transition['actions'][agent_id])
                batch['next_states'][agent_id].append(transition['next_states'][agent_id])
                batch['rewards'][agent_id].append(transition['rewards'][agent_id])
                batch['dones'][agent_id].append(transition['dones'][agent_id])
        
        return batch
    
    def __len__(self) -> int:
        """Return current size of the buffer."""
        return len(self.memory)
    
    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough samples for training."""
        return len(self.memory) >= batch_size


if __name__ == "__main__":
    # Example usage and testing
    print("Testing replay buffers...")
    
    # Test standard replay buffer
    print("\\n1. Testing ReplayBuffer:")
    buffer = ReplayBuffer(capacity=1000)
    
    # Add some sample transitions
    for i in range(100):
        state = np.random.random(4)
        action = np.random.randint(0, 2)
        next_state = np.random.random(4)
        reward = np.random.random()
        done = np.random.random() > 0.9
        
        buffer.push(state, action, next_state, reward, done)
    
    print(f"Buffer size: {len(buffer)}")
    
    # Sample batch
    if buffer.is_ready(32):
        batch = buffer.sample(32)
        print(f"Sampled batch of size: {len(batch)}")
    
    # Test prioritized replay buffer
    print("\\n2. Testing PrioritizedReplayBuffer:")
    pri_buffer = PrioritizedReplayBuffer(capacity=1000)
    
    # Add some sample transitions
    for i in range(100):
        state = np.random.random(4)
        action = np.random.randint(0, 2)
        next_state = np.random.random(4)
        reward = np.random.random()
        done = np.random.random() > 0.9
        
        pri_buffer.push(state, action, next_state, reward, done)
    
    print(f"Prioritized buffer size: {len(pri_buffer)}")
    
    # Sample batch with priorities
    if pri_buffer.is_ready(32):
        transitions, indices, weights = pri_buffer.sample(32)
        print(f"Sampled batch of size: {len(transitions)}")
        print(f"Importance weights shape: {weights.shape}")
        
        # Update priorities (simulate TD errors)
        td_errors = np.random.random(32)
        pri_buffer.update_priorities(indices, td_errors)
        print("Updated priorities")
    
    # Test rollout buffer
    print("\\n3. Testing RolloutBuffer:")
    rollout_buffer = RolloutBuffer(capacity=1000, state_dim=4)
    
    # Add some sample steps
    for i in range(100):
        state = torch.randn(4)
        action = np.random.randint(0, 2)
        log_prob = np.random.random()
        reward = np.random.random()
        value = np.random.random()
        done = np.random.random() > 0.9
        
        rollout_buffer.store(state, action, log_prob, reward, value, done)
    
    print(f"Rollout buffer size: {len(rollout_buffer)}")
    
    # Get data and compute returns
    states, actions, log_probs, rewards, values, dones = rollout_buffer.get()
    returns, advantages = rollout_buffer.compute_returns_and_advantages(0.0)
    
    print(f"States shape: {states.shape}")
    print(f"Returns shape: {returns.shape}")
    print(f"Advantages shape: {advantages.shape}")
    
    print("\\nAll tests completed successfully!")
