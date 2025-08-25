"""
Q-Learning Implementation for Taxi Environment

This module implements a Q-learning agent for the discrete Taxi environment,
demonstrating tabular reinforcement learning in a classic grid world setting.

Author: Dinesh Saggurthi
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from typing import Tuple, Dict, List, Optional
import pickle
import os
import seaborn as sns


class TaxiQAgent:
    """
    Q-Learning agent for the discrete Taxi environment.
    
    This agent learns to navigate a taxi in a grid world to pick up and drop off
    passengers at designated locations using tabular Q-learning.
    """
    
    def __init__(
        self,
        env: gym.Env,
        alpha: float = 0.1,
        gamma: float = 0.9,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.01,
        min_epsilon: float = 0.1
    ):
        """
        Initialize the Taxi Q-Learning Agent.
        
        Args:
            env: Gymnasium Taxi environment
            alpha: Learning rate
            gamma: Discount factor
            epsilon: Initial exploration rate
            epsilon_decay: Exploration decay rate
            min_epsilon: Minimum exploration rate
        """
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        
        # Get environment dimensions
        self.state_size = env.observation_space.n
        self.action_size = env.action_space.n
        
        # Initialize Q-table with zeros
        self.q_table = np.zeros([self.state_size, self.action_size])
        
        # Training statistics
        self.training_stats = {
            'episode_rewards': [],
            'episode_lengths': [],
            'epsilon_values': [],
            'success_rate': [],
            'q_table_stats': []
        }
        
        # Action names for interpretation
        self.action_names = {
            0: 'South',
            1: 'North', 
            2: 'East',
            3: 'West',
            4: 'Pickup',
            5: 'Dropoff'
        }
        
        print(f"Initialized Taxi Q-Learning Agent:")
        print(f"  State space size: {self.state_size}")
        print(f"  Action space size: {self.action_size}")
        print(f"  Actions: {self.action_names}")
    
    def choose_action(self, state: int, training: bool = True) -> int:
        """
        Choose action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: Whether in training mode (affects exploration)
            
        Returns:
            Selected action
        """
        if training and np.random.random() < self.epsilon:
            # Explore: random action
            return self.env.action_space.sample()
        else:
            # Exploit: best action according to Q-table
            return np.argmax(self.q_table[state])
    
    def update_q_value(self, state: int, action: int, reward: float, next_state: int) -> None:
        """
        Update Q-value using Q-learning update rule.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
        """
        old_value = self.q_table[state, action]
        next_max = np.max(self.q_table[next_state])
        new_value = (1 - self.alpha) * old_value + self.alpha * (reward + self.gamma * next_max)
        self.q_table[state, action] = new_value
    
    def update_epsilon(self) -> None:
        """Update exploration rate with decay."""
        self.epsilon = max(self.min_epsilon, self.epsilon * (1 - self.epsilon_decay))
        self.training_stats['epsilon_values'].append(self.epsilon)
    
    def train(self, num_episodes: int = 10000, max_steps: int = 200, 
              save_interval: int = 1000, verbose: bool = True) -> None:
        """
        Train the Q-learning agent.
        
        Args:
            num_episodes: Number of training episodes
            max_steps: Maximum steps per episode
            save_interval: Frequency of progress reporting
            verbose: Whether to print training progress
        """
        if verbose:
            print(f"\\nStarting Q-learning training for {num_episodes} episodes...")
        
        # For computing rolling averages and success rate
        recent_rewards = deque(maxlen=100)
        recent_successes = deque(maxlen=100)
        
        for episode in range(num_episodes):
            # Reset environment
            state, _ = self.env.reset()
            total_reward = 0
            steps = 0
            success = False
            
            for step in range(max_steps):
                # Choose and execute action
                action = self.choose_action(state, training=True)
                next_state, reward, done, truncated, info = self.env.step(action)
                done = done or truncated
                
                # Update Q-value
                self.update_q_value(state, action, reward, next_state)
                
                # Update state and statistics
                state = next_state
                total_reward += reward
                steps += 1
                
                # Check if episode completed successfully (reward = 20 for successful dropoff)
                if reward == 20:
                    success = True
                
                if done:
                    break
            
            # Update exploration rate
            self.update_epsilon()
            
            # Store statistics
            self.training_stats['episode_rewards'].append(total_reward)
            self.training_stats['episode_lengths'].append(steps)
            recent_rewards.append(total_reward)
            recent_successes.append(1 if success else 0)
            
            # Calculate success rate
            success_rate = np.mean(recent_successes) if recent_successes else 0
            self.training_stats['success_rate'].append(success_rate)
            
            # Store Q-table statistics periodically
            if episode % 1000 == 0:
                q_mean = np.mean(self.q_table)
                q_std = np.std(self.q_table)
                q_max = np.max(self.q_table)
                q_min = np.min(self.q_table)
                non_zero_count = np.count_nonzero(self.q_table)
                
                self.training_stats['q_table_stats'].append({
                    'episode': episode,
                    'mean': q_mean,
                    'std': q_std,
                    'max': q_max,
                    'min': q_min,
                    'non_zero_entries': non_zero_count,
                    'sparsity': 1 - (non_zero_count / self.q_table.size)
                })
            
            # Print progress
            if verbose and episode % save_interval == 0 and episode > 0:
                avg_reward = np.mean(recent_rewards)
                avg_steps = np.mean(list(recent_rewards))
                print(f"Episode {episode:6d}, Avg Reward: {avg_reward:8.2f}, "
                      f"Success Rate: {success_rate:5.1%}, Epsilon: {self.epsilon:.3f}")
        
        if verbose:
            print("Training completed!")
            final_success_rate = np.mean(recent_successes) if recent_successes else 0
            print(f"Final success rate: {final_success_rate:.1%}")
    
    def evaluate(self, num_episodes: int = 100, max_steps: int = 200, 
                render: bool = False, verbose: bool = True) -> Tuple[float, float]:
        """
        Evaluate the trained agent.
        
        Args:
            num_episodes: Number of evaluation episodes
            max_steps: Maximum steps per episode
            render: Whether to render the environment
            verbose: Whether to print evaluation progress
            
        Returns:
            Tuple of (average_reward, success_rate)
        """
        if verbose:
            print(f"\\nEvaluating agent over {num_episodes} episodes...")
        
        total_rewards = []
        episode_lengths = []
        successes = []
        
        for episode in range(num_episodes):
            state, _ = self.env.reset()
            total_reward = 0
            steps = 0
            success = False
            
            for step in range(max_steps):
                # Choose best action (no exploration)
                action = self.choose_action(state, training=False)
                next_state, reward, done, truncated, info = self.env.step(action)
                done = done or truncated
                
                if render:
                    self.env.render()
                    print(f"Step {step}: Action {action} ({self.action_names[action]}), "
                          f"Reward {reward}, State {next_state}")
                
                state = next_state
                total_reward += reward
                steps += 1
                
                # Check for successful completion
                if reward == 20:
                    success = True
                
                if done:
                    break
            
            total_rewards.append(total_reward)
            episode_lengths.append(steps)
            successes.append(success)
            
            if verbose and episode % 20 == 0:
                status = "SUCCESS" if success else "FAIL"
                print(f"Episode {episode:3d}: Reward {total_reward:6.1f}, "
                      f"Steps {steps:3d}, {status}")
        
        avg_reward = np.mean(total_rewards)
        success_rate = np.mean(successes)
        avg_length = np.mean(episode_lengths)
        
        if verbose:
            print(f"\\nEvaluation Results:")
            print(f"  Average Reward: {avg_reward:.2f} ± {np.std(total_rewards):.2f}")
            print(f"  Success Rate: {success_rate:.1%}")
            print(f"  Average Steps: {avg_length:.1f} ± {np.std(episode_lengths):.1f}")
            print(f"  Best Episode: {np.max(total_rewards):.1f} reward")
            print(f"  Worst Episode: {np.min(total_rewards):.1f} reward")
        
        return avg_reward, success_rate
    
    def save_model(self, filepath: str) -> None:
        """Save the trained Q-table and statistics."""
        save_data = {
            'q_table': self.q_table,
            'training_stats': self.training_stats,
            'hyperparameters': {
                'alpha': self.alpha,
                'gamma': self.gamma,
                'epsilon': self.epsilon,
                'epsilon_decay': self.epsilon_decay,
                'min_epsilon': self.min_epsilon,
                'state_size': self.state_size,
                'action_size': self.action_size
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
        self.training_stats = save_data['training_stats']
        
        # Load hyperparameters
        hyperparams = save_data['hyperparameters']
        self.alpha = hyperparams['alpha']
        self.gamma = hyperparams['gamma']
        self.epsilon = hyperparams['min_epsilon']  # Set to minimum for evaluation
        self.epsilon_decay = hyperparams['epsilon_decay']
        self.min_epsilon = hyperparams['min_epsilon']
        
        print(f"Model loaded from {filepath}")
    
    def plot_training_stats(self) -> None:
        """Plot comprehensive training statistics."""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Episode rewards
        axes[0, 0].plot(self.training_stats['episode_rewards'], alpha=0.6)
        if len(self.training_stats['episode_rewards']) > 100:
            # Add moving average
            moving_avg = np.convolve(
                self.training_stats['episode_rewards'], 
                np.ones(100)/100, 
                mode='valid'
            )
            axes[0, 0].plot(range(99, len(self.training_stats['episode_rewards'])), 
                           moving_avg, 'r-', linewidth=2, label='Moving Avg (100)')
            axes[0, 0].legend()
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True)
        
        # Success rate
        axes[0, 1].plot(self.training_stats['success_rate'], 'g-', linewidth=2)
        axes[0, 1].set_title('Success Rate')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Success Rate')
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].grid(True)
        
        # Episode lengths
        axes[0, 2].plot(self.training_stats['episode_lengths'], alpha=0.6)
        if len(self.training_stats['episode_lengths']) > 100:
            moving_avg = np.convolve(
                self.training_stats['episode_lengths'], 
                np.ones(100)/100, 
                mode='valid'
            )
            axes[0, 2].plot(range(99, len(self.training_stats['episode_lengths'])), 
                           moving_avg, 'r-', linewidth=2, label='Moving Avg (100)')
            axes[0, 2].legend()
        axes[0, 2].set_title('Episode Lengths')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Steps')
        axes[0, 2].grid(True)
        
        # Epsilon decay
        axes[1, 0].plot(self.training_stats['epsilon_values'], 'orange', linewidth=2)
        axes[1, 0].set_title('Exploration Rate (Epsilon)')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Epsilon')
        axes[1, 0].grid(True)
        
        # Q-table evolution
        if self.training_stats['q_table_stats']:
            episodes = [stat['episode'] for stat in self.training_stats['q_table_stats']]
            means = [stat['mean'] for stat in self.training_stats['q_table_stats']]
            maxs = [stat['max'] for stat in self.training_stats['q_table_stats']]
            mins = [stat['min'] for stat in self.training_stats['q_table_stats']]
            
            axes[1, 1].plot(episodes, means, 'b-', label='Mean', linewidth=2)
            axes[1, 1].plot(episodes, maxs, 'g--', label='Max', linewidth=1)
            axes[1, 1].plot(episodes, mins, 'r--', label='Min', linewidth=1)
            axes[1, 1].set_title('Q-Table Value Evolution')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Q-Value')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        # Reward distribution
        axes[1, 2].hist(self.training_stats['episode_rewards'], bins=30, alpha=0.7, edgecolor='black')
        axes[1, 2].set_title('Reward Distribution')
        axes[1, 2].set_xlabel('Reward')
        axes[1, 2].set_ylabel('Frequency')
        axes[1, 2].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def visualize_q_table(self, save_path: Optional[str] = None) -> None:
        """Visualize the Q-table as a heatmap."""
        plt.figure(figsize=(12, 8))
        
        # Create heatmap
        sns.heatmap(self.q_table.T, 
                   cmap='RdYlBu_r',
                   center=0,
                   xticklabels=False,
                   yticklabels=[self.action_names[i] for i in range(self.action_size)],
                   cbar_kws={'label': 'Q-Value'})
        
        plt.title('Q-Table Visualization\\n(States vs Actions)')
        plt.xlabel('States')
        plt.ylabel('Actions')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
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
            'positive_entries': np.sum(self.q_table > 0),
            'non_zero_entries': np.count_nonzero(self.q_table)
        }
        
        analysis['sparsity'] = 1 - (analysis['non_zero_entries'] / analysis['total_entries'])
        
        # Action preferences
        action_preferences = np.argmax(self.q_table, axis=1)
        action_counts = np.bincount(action_preferences, minlength=self.action_size)
        analysis['action_preferences'] = {
            self.action_names[i]: count for i, count in enumerate(action_counts)
        }
        
        print("Q-Table Analysis:")
        print(f"  Shape: {analysis['shape']}")
        print(f"  Total entries: {analysis['total_entries']:,}")
        print(f"  Non-zero entries: {analysis['non_zero_entries']:,} ({100*(1-analysis['sparsity']):.1f}%)")
        print(f"  Sparsity: {100*analysis['sparsity']:.1f}%")
        print(f"  Mean Q-value: {analysis['mean']:.4f}")
        print(f"  Std Q-value: {analysis['std']:.4f}")
        print(f"  Min Q-value: {analysis['min']:.4f}")
        print(f"  Max Q-value: {analysis['max']:.4f}")
        print(f"  Negative entries: {analysis['negative_entries']:,} ({100*analysis['negative_entries']/analysis['total_entries']:.1f}%)")
        print(f"  Positive entries: {analysis['positive_entries']:,} ({100*analysis['positive_entries']/analysis['total_entries']:.1f}%)")
        
        print("\\n  Preferred Actions by State:")
        for action, count in analysis['action_preferences'].items():
            percentage = 100 * count / self.state_size
            print(f"    {action}: {count:3d} states ({percentage:5.1f}%)")
        
        return analysis
    
    def get_policy(self, state: int) -> Tuple[int, str, float]:
        """
        Get the policy (best action) for a given state.
        
        Args:
            state: State to query
            
        Returns:
            Tuple of (action_index, action_name, q_value)
        """
        best_action = np.argmax(self.q_table[state])
        best_q_value = self.q_table[state, best_action]
        action_name = self.action_names[best_action]
        
        return best_action, action_name, best_q_value


def main():
    """Main function demonstrating the Q-learning agent on Taxi."""
    # Create environment
    env = gym.make("Taxi-v3", render_mode="ansi")
    
    print("Environment Info:")
    print(f"  Observation Space: {env.observation_space}")
    print(f"  Action Space: {env.action_space}")
    
    # Initialize agent
    agent = TaxiQAgent(
        env=env,
        alpha=0.1,
        gamma=0.9,
        epsilon=1.0,
        epsilon_decay=0.01,
        min_epsilon=0.1
    )
    
    # Train agent
    agent.train(num_episodes=10000, save_interval=1000)
    
    # Evaluate agent
    avg_reward, success_rate = agent.evaluate(num_episodes=100)
    
    # Analyze Q-table
    agent.analyze_q_table()
    
    # Plot training statistics
    agent.plot_training_stats()
    
    # Visualize Q-table
    agent.visualize_q_table()
    
    # Save trained model
    agent.save_model("saved_models/taxi_q_learning.pkl")
    
    # Demonstrate a few episodes with rendering
    print("\\nDemonstrating trained agent:")
    for i in range(3):
        print(f"\\n--- Episode {i+1} ---")
        state, _ = env.reset()
        total_reward = 0
        steps = 0
        
        print(env.render())
        
        for step in range(50):  # Limit steps for demo
            action, action_name, q_value = agent.get_policy(state)
            next_state, reward, done, truncated, info = env.step(action)
            
            print(f"Step {step+1}: {action_name} (Q={q_value:.2f}) -> Reward: {reward}")
            print(env.render())
            
            state = next_state
            total_reward += reward
            steps += 1
            
            if done or truncated:
                break
        
        print(f"Episode {i+1} completed: {total_reward} total reward in {steps} steps")
    
    # Close environment
    env.close()


if __name__ == "__main__":
    main()
