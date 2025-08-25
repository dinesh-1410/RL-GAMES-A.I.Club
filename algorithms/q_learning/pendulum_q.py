"""
Q-Learning Implementation for Pendulum Environment

This module implements a Q-learning agent for the continuous Pendulum environment
using state and action space discretization techniques.

Author: Dinesh Saggurthi
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from typing import Tuple, Dict, List, Optional
import pickle
import os


class DiscreteAgent:
    """
    Q-Learning agent for continuous environments with discretization.
    
    This agent discretizes both state and action spaces to apply tabular Q-learning
    to continuous control problems like the Pendulum environment.
    """
    
    def __init__(
        self,
        env: gym.Env,
        discrete_state_size: List[int],
        discrete_action_space_size: int,
        gamma: float = 0.95,
        alpha: float = 0.1,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.001,
        min_epsilon: float = 0.1
    ):
        """
        Initialize the Discrete Q-Learning Agent.
        
        Args:
            env: Gymnasium environment
            discrete_state_size: List of discrete bins for each state dimension
            discrete_action_space_size: Number of discrete actions
            gamma: Discount factor
            alpha: Learning rate
            epsilon: Initial exploration rate
            epsilon_decay: Exploration decay rate
            min_epsilon: Minimum exploration rate
        """
        self.env = env
        self.discrete_state_size = discrete_state_size
        self.discrete_action_space_size = discrete_action_space_size
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        
        # Initialize Q-table with small negative values for faster learning
        self.q_table = np.random.uniform(
            low=-2, high=0, 
            size=(discrete_state_size + [discrete_action_space_size])
        )
        
        # Create discrete action space mapping
        self.action_space = self._create_discrete_action_space()
        
        # Calculate discrete state window size
        self.discrete_state_win_size = self._calculate_state_window_size()
        
        # Training statistics
        self.training_stats = {
            'episode_rewards': [],
            'episode_lengths': [],
            'epsilon_values': [],
            'q_table_stats': []
        }
        
    def _create_discrete_action_space(self) -> Dict[int, List[float]]:
        """
        Create discrete action space mapping.
        
        Returns:
            Dictionary mapping discrete action indices to continuous action values
        """
        action_space = {}
        action_range = self.env.action_space.high - self.env.action_space.low
        action_step = action_range / (self.discrete_action_space_size - 1)
        
        for i in range(self.discrete_action_space_size):
            action_value = self.env.action_space.low + (i * action_step)
            action_space[i] = action_value.tolist()
            
        return action_space
    
    def _calculate_state_window_size(self) -> np.ndarray:
        """
        Calculate window size for state space discretization.
        
        Returns:
            Array of window sizes for each state dimension
        """
        state_range = self.env.observation_space.high - self.env.observation_space.low
        discrete_state_win_size = state_range / np.array([size - 1 for size in self.discrete_state_size])
        return discrete_state_win_size
    
    def get_discrete_state(self, state: np.ndarray) -> Tuple[int, ...]:
        """
        Convert continuous state to discrete state indices.
        
        Args:
            state: Continuous state array
            
        Returns:
            Tuple of discrete state indices
        """
        # Handle infinite values in observation space
        state = np.clip(state, self.env.observation_space.low, self.env.observation_space.high)
        
        discrete_state = (state - self.env.observation_space.low) / self.discrete_state_win_size
        discrete_state = np.clip(discrete_state, 0, np.array(self.discrete_state_size) - 1)
        
        return tuple(discrete_state.astype(np.int32))\n    
    def choose_action(self, discrete_state: Tuple[int, ...], training: bool = True) -> int:
        """
        Choose action using epsilon-greedy policy.
        
        Args:
            discrete_state: Current discrete state
            training: Whether in training mode (affects exploration)
            
        Returns:
            Selected action index
        """
        if training and np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.randint(0, self.discrete_action_space_size)
        else:
            # Exploit: best action according to Q-table
            return np.argmax(self.q_table[discrete_state])
    
    def update_q_value(
        self, 
        discrete_state: Tuple[int, ...], 
        action: int, 
        reward: float, 
        next_discrete_state: Tuple[int, ...]
    ) -> None:
        """
        Update Q-value using Q-learning update rule.
        
        Args:
            discrete_state: Current discrete state
            action: Action taken
            reward: Reward received
            next_discrete_state: Next discrete state
        """
        current_q = self.q_table[discrete_state + (action,)]
        max_future_q = np.max(self.q_table[next_discrete_state])
        new_q = (1 - self.alpha) * current_q + self.alpha * (reward + self.gamma * max_future_q)
        self.q_table[discrete_state + (action,)] = new_q
    
    def update_epsilon(self) -> None:
        """Update exploration rate with decay."""
        self.epsilon = max(self.min_epsilon, self.epsilon * (1 - self.epsilon_decay))
        self.training_stats['epsilon_values'].append(self.epsilon)
    
    def train(self, num_episodes: int = 50000, max_steps: int = 200, 
              save_interval: int = 5000, verbose: bool = True) -> None:
        """
        Train the Q-learning agent.
        
        Args:
            num_episodes: Number of training episodes
            max_steps: Maximum steps per episode
            save_interval: Frequency of progress reporting
            verbose: Whether to print training progress
        """
        if verbose:
            print(f"Starting Q-learning training for {num_episodes} episodes...")
            print(f"State space: {self.discrete_state_size}")
            print(f"Action space: {self.discrete_action_space_size}")
        
        # For computing rolling averages
        recent_rewards = deque(maxlen=1000)
        
        for episode in range(num_episodes):
            # Reset environment
            state, _ = self.env.reset()
            discrete_state = self.get_discrete_state(state)
            
            total_reward = 0
            steps = 0
            
            for step in range(max_steps):
                # Choose and execute action
                action = self.choose_action(discrete_state, training=True)
                continuous_action = self.action_space[action]
                
                next_state, reward, done, truncated, info = self.env.step(continuous_action)
                done = done or truncated
                
                # Get next discrete state
                next_discrete_state = self.get_discrete_state(next_state)
                
                # Update Q-value
                self.update_q_value(discrete_state, action, reward, next_discrete_state)
                
                # Update state
                discrete_state = next_discrete_state
                total_reward += reward
                steps += 1
                
                if done:
                    break
            
            # Update exploration rate
            self.update_epsilon()
            
            # Store statistics
            self.training_stats['episode_rewards'].append(total_reward)
            self.training_stats['episode_lengths'].append(steps)
            recent_rewards.append(total_reward)
            
            # Store Q-table statistics periodically
            if episode % 1000 == 0:
                q_mean = np.mean(self.q_table)
                q_std = np.std(self.q_table)
                q_max = np.max(self.q_table)
                q_min = np.min(self.q_table)
                self.training_stats['q_table_stats'].append({
                    'episode': episode,
                    'mean': q_mean,
                    'std': q_std,
                    'max': q_max,
                    'min': q_min
                })
            
            # Print progress
            if verbose and episode % save_interval == 0 and episode > 0:
                avg_reward = np.mean(recent_rewards)
                print(f"Episode {episode:6d}, Avg Reward: {avg_reward:8.2f}, "
                      f"Epsilon: {self.epsilon:.3f}, Steps: {steps:3d}")
        
        if verbose:
            print("Training completed!")
    
    def evaluate(self, num_episodes: int = 1000, max_steps: int = 200, 
                render: bool = False, verbose: bool = True) -> float:
        """
        Evaluate the trained agent.
        
        Args:
            num_episodes: Number of evaluation episodes
            max_steps: Maximum steps per episode
            render: Whether to render the environment
            verbose: Whether to print evaluation progress
            
        Returns:
            Average reward over evaluation episodes
        """
        if verbose:
            print(f"Evaluating agent over {num_episodes} episodes...")
        
        total_rewards = []
        episode_lengths = []
        
        for episode in range(num_episodes):
            state, _ = self.env.reset()
            discrete_state = self.get_discrete_state(state)
            
            total_reward = 0
            steps = 0
            
            for step in range(max_steps):
                # Choose best action (no exploration)
                action = self.choose_action(discrete_state, training=False)
                continuous_action = self.action_space[action]
                
                next_state, reward, done, truncated, info = self.env.step(continuous_action)
                done = done or truncated
                
                if render:
                    self.env.render()
                
                discrete_state = self.get_discrete_state(next_state)
                total_reward += reward
                steps += 1
                
                if done:
                    break
            
            total_rewards.append(total_reward)
            episode_lengths.append(steps)
            
            if verbose and episode % 100 == 0:
                print(f"Evaluation Episode {episode:4d}, Reward: {total_reward:8.2f}")
        
        avg_reward = np.mean(total_rewards)
        avg_length = np.mean(episode_lengths)
        
        if verbose:
            print(f"\\nEvaluation Results:")
            print(f"Average Reward: {avg_reward:.2f} ± {np.std(total_rewards):.2f}")
            print(f"Average Episode Length: {avg_length:.1f} ± {np.std(episode_lengths):.1f}")
            print(f"Best Episode Reward: {np.max(total_rewards):.2f}")
            print(f"Worst Episode Reward: {np.min(total_rewards):.2f}")
        
        return avg_reward
    
    def save_model(self, filepath: str) -> None:
        """Save the trained Q-table and statistics."""
        save_data = {
            'q_table': self.q_table,
            'action_space': self.action_space,
            'discrete_state_win_size': self.discrete_state_win_size,
            'training_stats': self.training_stats,
            'hyperparameters': {
                'discrete_state_size': self.discrete_state_size,
                'discrete_action_space_size': self.discrete_action_space_size,
                'gamma': self.gamma,
                'alpha': self.alpha,
                'epsilon': self.epsilon,
                'epsilon_decay': self.epsilon_decay,
                'min_epsilon': self.min_epsilon
            }
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(save_data, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load a trained Q-table and statistics."""
        with open(filepath, 'rb') as f:
            save_data = pickle.load(f)
        
        self.q_table = save_data['q_table']
        self.action_space = save_data['action_space']
        self.discrete_state_win_size = save_data['discrete_state_win_size']
        self.training_stats = save_data['training_stats']
        
        # Load hyperparameters
        hyperparams = save_data['hyperparameters']
        self.discrete_state_size = hyperparams['discrete_state_size']
        self.discrete_action_space_size = hyperparams['discrete_action_space_size']
        self.gamma = hyperparams['gamma']
        self.alpha = hyperparams['alpha']
        self.epsilon = hyperparams['min_epsilon']  # Set to minimum for evaluation
        
        print(f"Model loaded from {filepath}")
    
    def plot_training_stats(self) -> None:
        """Plot comprehensive training statistics."""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Episode rewards
        axes[0, 0].plot(self.training_stats['episode_rewards'])
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True)
        
        # Moving average rewards
        if len(self.training_stats['episode_rewards']) > 1000:
            moving_avg = np.convolve(
                self.training_stats['episode_rewards'], 
                np.ones(1000)/1000, 
                mode='valid'
            )
            axes[0, 1].plot(moving_avg, 'r-', linewidth=2)
            axes[0, 1].set_title('Moving Average Reward (1000 episodes)')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Reward')
            axes[0, 1].grid(True)
        
        # Episode lengths
        axes[0, 2].plot(self.training_stats['episode_lengths'])
        axes[0, 2].set_title('Episode Lengths')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Steps')
        axes[0, 2].grid(True)
        
        # Epsilon decay
        axes[1, 0].plot(self.training_stats['epsilon_values'])
        axes[1, 0].set_title('Exploration Rate (Epsilon)')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Epsilon')
        axes[1, 0].grid(True)
        
        # Q-table statistics
        if self.training_stats['q_table_stats']:
            episodes = [stat['episode'] for stat in self.training_stats['q_table_stats']]
            means = [stat['mean'] for stat in self.training_stats['q_table_stats']]
            stds = [stat['std'] for stat in self.training_stats['q_table_stats']]
            
            axes[1, 1].plot(episodes, means, label='Mean', linewidth=2)
            axes[1, 1].fill_between(episodes, 
                                  np.array(means) - np.array(stds),
                                  np.array(means) + np.array(stds),
                                  alpha=0.3)
            axes[1, 1].set_title('Q-Table Statistics')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Q-Value')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        # Reward histogram
        axes[1, 2].hist(self.training_stats['episode_rewards'], bins=50, alpha=0.7)
        axes[1, 2].set_title('Reward Distribution')
        axes[1, 2].set_xlabel('Reward')
        axes[1, 2].set_ylabel('Frequency')
        axes[1, 2].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def analyze_q_table(self) -> Dict:
        """Analyze the learned Q-table."""
        analysis = {
            'shape': self.q_table.shape,
            'total_entries': self.q_table.size,
            'mean': np.mean(self.q_table),
            'std': np.std(self.q_table),
            'min': np.min(self.q_table),
            'max': np.max(self.q_table),
            'zero_entries': np.sum(self.q_table == 0),
            'negative_entries': np.sum(self.q_table < 0),
            'positive_entries': np.sum(self.q_table > 0)
        }
        
        print("Q-Table Analysis:")
        print(f"  Shape: {analysis['shape']}")
        print(f"  Total entries: {analysis['total_entries']:,}")
        print(f"  Mean Q-value: {analysis['mean']:.4f}")
        print(f"  Std Q-value: {analysis['std']:.4f}")
        print(f"  Min Q-value: {analysis['min']:.4f}")
        print(f"  Max Q-value: {analysis['max']:.4f}")
        print(f"  Zero entries: {analysis['zero_entries']:,} ({100*analysis['zero_entries']/analysis['total_entries']:.1f}%)")
        print(f"  Negative entries: {analysis['negative_entries']:,} ({100*analysis['negative_entries']/analysis['total_entries']:.1f}%)")
        print(f"  Positive entries: {analysis['positive_entries']:,} ({100*analysis['positive_entries']/analysis['total_entries']:.1f}%)")
        
        return analysis


def main():
    """Main function demonstrating the Q-learning agent on Pendulum."""
    # Create environment
    env = gym.make("Pendulum-v1")
    
    print("Environment Info:")
    print(f"  Observation Space: {env.observation_space}")
    print(f"  Action Space: {env.action_space}")
    
    # Initialize agent
    agent = DiscreteAgent(
        env=env,
        discrete_state_size=[21, 21, 65],  # [cos(theta), sin(theta), theta_dot]
        discrete_action_space_size=17,      # Torque discretization
        gamma=0.95,
        alpha=0.1,
        epsilon=1.0,
        epsilon_decay=0.001,
        min_epsilon=0.1
    )
    
    print(f"\\nDiscrete Action Space: {agent.action_space}")
    
    # Train agent
    agent.train(num_episodes=50000, save_interval=10000)
    
    # Evaluate agent
    agent.evaluate(num_episodes=1000)
    
    # Analyze Q-table
    agent.analyze_q_table()
    
    # Plot training statistics
    agent.plot_training_stats()
    
    # Save trained model
    agent.save_model("saved_models/pendulum_q_learning.pkl")
    
    # Close environment
    env.close()


if __name__ == "__main__":
    main()
