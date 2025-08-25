"""
Visualization Utilities for RL Games

This module provides comprehensive visualization tools for analyzing and
displaying reinforcement learning training results, agent performance,
and environment interactions.

Author: Dinesh Saggurthi
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional, Tuple, Any
import pandas as pd
from collections import defaultdict
import os
from datetime import datetime


class RLVisualizer:
    """
    Comprehensive visualization toolkit for reinforcement learning experiments.
    """
    
    def __init__(self, style: str = 'seaborn-v0_8', figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize the visualizer.
        
        Args:
            style: Matplotlib style to use
            figsize: Default figure size
        """
        self.style = style
        self.figsize = figsize
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                      '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        
        # Set style
        try:
            plt.style.use(style)
        except:
            print(f"Style '{style}' not available, using default")
        
        # Set seaborn parameters
        sns.set_palette(self.colors)
    
    def plot_training_curve(
        self,
        rewards: List[float],
        title: str = "Training Curve",
        window: int = 100,
        save_path: Optional[str] = None,
        show_episodes: bool = True
    ) -> None:
        """
        Plot training curve with moving average.
        
        Args:
            rewards: List of episode rewards
            title: Plot title
            window: Window size for moving average
            save_path: Path to save the plot
            show_episodes: Whether to show individual episodes
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        episodes = np.arange(len(rewards))
        
        # Plot individual episodes (with transparency)
        if show_episodes:
            ax.plot(episodes, rewards, alpha=0.3, color=self.colors[0], 
                   label=f'Episode Rewards')
        
        # Plot moving average
        if len(rewards) >= window:
            moving_avg = self._moving_average(rewards, window)
            ax.plot(episodes[window-1:], moving_avg, 
                   color=self.colors[1], linewidth=2, 
                   label=f'Moving Average ({window} episodes)')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_multiple_training_curves(
        self,
        experiments: Dict[str, List[float]],
        title: str = "Training Curves Comparison",
        window: int = 100,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot multiple training curves for comparison.
        
        Args:
            experiments: Dictionary of experiment_name -> rewards
            title: Plot title
            window: Window size for moving average
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for i, (name, rewards) in enumerate(experiments.items()):
            color = self.colors[i % len(self.colors)]
            
            # Plot moving average
            if len(rewards) >= window:
                moving_avg = self._moving_average(rewards, window)
                episodes = np.arange(window-1, len(rewards))
                ax.plot(episodes, moving_avg, color=color, linewidth=2, label=name)
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_loss_curves(
        self,
        losses: Dict[str, List[float]],
        title: str = "Loss Curves",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot loss curves for different loss components.
        
        Args:
            losses: Dictionary of loss_name -> loss_values
            title: Plot title
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(1, len(losses), figsize=(4*len(losses), 6))
        if len(losses) == 1:
            axes = [axes]
        
        for i, (loss_name, loss_values) in enumerate(losses.items()):
            ax = axes[i]
            ax.plot(loss_values, color=self.colors[i % len(self.colors)], linewidth=2)
            ax.set_title(f'{loss_name} Loss')
            ax.set_xlabel('Update Step')
            ax.set_ylabel('Loss')
            ax.grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_exploration_curve(
        self,
        epsilon_values: List[float],
        title: str = "Exploration Rate",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot exploration rate (epsilon) over time.
        
        Args:
            epsilon_values: List of epsilon values
            title: Plot title
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(epsilon_values, color=self.colors[2], linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Epsilon')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_reward_distribution(
        self,
        rewards: List[float],
        title: str = "Reward Distribution",
        bins: int = 50,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot reward distribution histogram.
        
        Args:
            rewards: List of episode rewards
            title: Plot title
            bins: Number of histogram bins
            save_path: Path to save the plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.figsize)
        
        # Histogram
        ax1.hist(rewards, bins=bins, alpha=0.7, color=self.colors[0], edgecolor='black')
        ax1.set_xlabel('Reward')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Reward Histogram')
        ax1.grid(True, alpha=0.3)
        
        # Box plot
        ax2.boxplot(rewards, patch_artist=True, 
                   boxprops=dict(facecolor=self.colors[1], alpha=0.7))
        ax2.set_ylabel('Reward')
        ax2.set_title('Reward Box Plot')
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_q_table_heatmap(
        self,
        q_table: np.ndarray,
        action_names: Optional[List[str]] = None,
        title: str = "Q-Table Heatmap",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot Q-table as a heatmap.
        
        Args:
            q_table: Q-table array (states x actions)
            action_names: Names of actions for y-axis labels
            title: Plot title
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Create heatmap
        sns.heatmap(
            q_table.T,
            cmap='RdYlBu_r',
            center=0,
            xticklabels=False,
            yticklabels=action_names if action_names else True,
            cbar_kws={'label': 'Q-Value'},
            ax=ax
        )
        
        ax.set_title(title)
        ax.set_xlabel('States')
        ax.set_ylabel('Actions')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_action_distribution(
        self,
        actions: List[int],
        action_names: Optional[Dict[int, str]] = None,
        title: str = "Action Distribution",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot distribution of actions taken during training.
        
        Args:
            actions: List of actions taken
            action_names: Mapping of action indices to names
            title: Plot title
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Count actions
        unique_actions, counts = np.unique(actions, return_counts=True)
        
        # Create labels
        if action_names:
            labels = [action_names.get(action, f'Action {action}') 
                     for action in unique_actions]
        else:
            labels = [f'Action {action}' for action in unique_actions]
        
        # Create bar plot
        bars = ax.bar(labels, counts, color=self.colors[:len(unique_actions)])
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01*max(counts),
                   f'{count}', ha='center', va='bottom')
        
        ax.set_xlabel('Actions')
        ax.set_ylabel('Frequency')
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Rotate labels if needed
        if len(labels) > 5:
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_episode_length_analysis(
        self,
        episode_lengths: List[int],
        title: str = "Episode Length Analysis",
        window: int = 100,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot episode length analysis.
        
        Args:
            episode_lengths: List of episode lengths
            title: Plot title
            window: Window size for moving average
            save_path: Path to save the plot
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        episodes = np.arange(len(episode_lengths))
        
        # Episode lengths over time
        ax1.plot(episodes, episode_lengths, alpha=0.6, color=self.colors[0])
        if len(episode_lengths) >= window:
            moving_avg = self._moving_average(episode_lengths, window)
            ax1.plot(episodes[window-1:], moving_avg, 
                    color=self.colors[1], linewidth=2, 
                    label=f'Moving Average ({window})')
            ax1.legend()
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Episode Length')
        ax1.set_title('Episode Lengths Over Time')
        ax1.grid(True, alpha=0.3)
        
        # Episode length histogram
        ax2.hist(episode_lengths, bins=30, alpha=0.7, color=self.colors[2], edgecolor='black')
        ax2.set_xlabel('Episode Length')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Episode Length Distribution')
        ax2.grid(True, alpha=0.3)
        
        # Box plot
        ax3.boxplot(episode_lengths, patch_artist=True,
                   boxprops=dict(facecolor=self.colors[3], alpha=0.7))
        ax3.set_ylabel('Episode Length')
        ax3.set_title('Episode Length Statistics')
        ax3.grid(True, alpha=0.3)
        
        # Running statistics
        running_mean = np.cumsum(episode_lengths) / np.arange(1, len(episode_lengths) + 1)
        running_std = [np.std(episode_lengths[:i+1]) for i in range(len(episode_lengths))]
        
        ax4.plot(episodes, running_mean, color=self.colors[4], linewidth=2, label='Running Mean')
        ax4.fill_between(episodes, 
                        np.array(running_mean) - np.array(running_std),
                        np.array(running_mean) + np.array(running_std),
                        alpha=0.3, color=self.colors[4], label='±1 Std')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Episode Length')
        ax4.set_title('Running Statistics')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_comprehensive_analysis(
        self,
        training_data: Dict[str, Any],
        title: str = "Comprehensive Training Analysis",
        save_path: Optional[str] = None
    ) -> None:
        """
        Create a comprehensive analysis plot with multiple subplots.
        
        Args:
            training_data: Dictionary containing training statistics
            title: Overall title
            save_path: Path to save the plot
        """
        fig = plt.figure(figsize=(16, 12))
        
        # Episode rewards
        if 'episode_rewards' in training_data:
            ax1 = plt.subplot(3, 3, 1)
            rewards = training_data['episode_rewards']
            episodes = np.arange(len(rewards))
            ax1.plot(episodes, rewards, alpha=0.6, color=self.colors[0])
            
            if len(rewards) >= 100:
                moving_avg = self._moving_average(rewards, 100)
                ax1.plot(episodes[99:], moving_avg, color=self.colors[1], linewidth=2)
            
            ax1.set_title('Episode Rewards')
            ax1.set_xlabel('Episode')
            ax1.set_ylabel('Reward')
            ax1.grid(True, alpha=0.3)
        
        # Reward distribution
        if 'episode_rewards' in training_data:
            ax2 = plt.subplot(3, 3, 2)
            ax2.hist(training_data['episode_rewards'], bins=30, alpha=0.7, 
                    color=self.colors[2], edgecolor='black')
            ax2.set_title('Reward Distribution')
            ax2.set_xlabel('Reward')
            ax2.set_ylabel('Frequency')
            ax2.grid(True, alpha=0.3)
        
        # Exploration rate
        if 'epsilon_values' in training_data:
            ax3 = plt.subplot(3, 3, 3)
            ax3.plot(training_data['epsilon_values'], color=self.colors[3], linewidth=2)
            ax3.set_title('Exploration Rate')
            ax3.set_xlabel('Episode')
            ax3.set_ylabel('Epsilon')
            ax3.grid(True, alpha=0.3)
        
        # Episode lengths
        if 'episode_lengths' in training_data:
            ax4 = plt.subplot(3, 3, 4)
            lengths = training_data['episode_lengths']
            episodes = np.arange(len(lengths))
            ax4.plot(episodes, lengths, alpha=0.6, color=self.colors[4])
            
            if len(lengths) >= 100:
                moving_avg = self._moving_average(lengths, 100)
                ax4.plot(episodes[99:], moving_avg, color=self.colors[5], linewidth=2)
            
            ax4.set_title('Episode Lengths')
            ax4.set_xlabel('Episode')
            ax4.set_ylabel('Steps')
            ax4.grid(True, alpha=0.3)
        
        # Success rate (if available)
        if 'success_rate' in training_data:
            ax5 = plt.subplot(3, 3, 5)
            ax5.plot(training_data['success_rate'], color=self.colors[6], linewidth=2)
            ax5.set_title('Success Rate')
            ax5.set_xlabel('Episode')
            ax5.set_ylabel('Success Rate')
            ax5.set_ylim(0, 1)
            ax5.grid(True, alpha=0.3)
        
        # Loss curves (if available)
        if 'policy_losses' in training_data:
            ax6 = plt.subplot(3, 3, 6)
            ax6.plot(training_data['policy_losses'], color=self.colors[7], linewidth=2)
            ax6.set_title('Policy Loss')
            ax6.set_xlabel('Update')
            ax6.set_ylabel('Loss')
            ax6.grid(True, alpha=0.3)
        
        if 'value_losses' in training_data:
            ax7 = plt.subplot(3, 3, 7)
            ax7.plot(training_data['value_losses'], color=self.colors[8], linewidth=2)
            ax7.set_title('Value Loss')
            ax7.set_xlabel('Update')
            ax7.set_ylabel('Loss')
            ax7.grid(True, alpha=0.3)
        
        # Q-table statistics (if available)
        if 'q_table_stats' in training_data:
            ax8 = plt.subplot(3, 3, 8)
            stats = training_data['q_table_stats']
            episodes = [stat['episode'] for stat in stats]
            means = [stat['mean'] for stat in stats]
            ax8.plot(episodes, means, color=self.colors[0], linewidth=2)
            ax8.set_title('Q-Table Mean Values')
            ax8.set_xlabel('Episode')
            ax8.set_ylabel('Mean Q-Value')
            ax8.grid(True, alpha=0.3)
        
        # Performance summary (text)
        if 'episode_rewards' in training_data:
            ax9 = plt.subplot(3, 3, 9)
            ax9.axis('off')
            
            rewards = training_data['episode_rewards']
            summary_text = f"""
            Performance Summary:
            
            Total Episodes: {len(rewards):,}
            Final 100 Avg: {np.mean(rewards[-100:]):.2f}
            Best Episode: {np.max(rewards):.2f}
            Worst Episode: {np.min(rewards):.2f}
            Overall Mean: {np.mean(rewards):.2f}
            Overall Std: {np.std(rewards):.2f}
            """
            
            if 'success_rate' in training_data and training_data['success_rate']:
                final_success = training_data['success_rate'][-1]
                summary_text += f"Final Success Rate: {final_success:.1%}"
            
            ax9.text(0.1, 0.9, summary_text, transform=ax9.transAxes, 
                    fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_comparison_report(
        self,
        experiments: Dict[str, Dict[str, Any]],
        save_dir: str = "results/comparison"
    ) -> None:
        """
        Create a comprehensive comparison report for multiple experiments.
        
        Args:
            experiments: Dictionary of experiment_name -> training_data
            save_dir: Directory to save the report
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Performance comparison table
        performance_data = []
        for name, data in experiments.items():
            if 'episode_rewards' in data:
                rewards = data['episode_rewards']
                row = {
                    'Experiment': name,
                    'Final 100 Avg': np.mean(rewards[-100:]),
                    'Best Episode': np.max(rewards),
                    'Overall Mean': np.mean(rewards),
                    'Overall Std': np.std(rewards),
                    'Total Episodes': len(rewards)
                }
                
                if 'success_rate' in data and data['success_rate']:
                    row['Final Success Rate'] = data['success_rate'][-1]
                
                performance_data.append(row)
        
        # Save performance table
        df = pd.DataFrame(performance_data)
        df.to_csv(os.path.join(save_dir, 'performance_comparison.csv'), index=False)
        
        # Plot comparisons
        reward_data = {name: data['episode_rewards'] 
                      for name, data in experiments.items() 
                      if 'episode_rewards' in data}
        
        if reward_data:
            self.plot_multiple_training_curves(
                reward_data,
                title="Training Curves Comparison",
                save_path=os.path.join(save_dir, 'training_curves_comparison.png')
            )
        
        print(f"Comparison report saved to {save_dir}")
        print("Performance Comparison:")
        print(df.to_string(index=False))
    
    def _moving_average(self, data: List[float], window: int) -> np.ndarray:
        """Calculate moving average."""
        return np.convolve(data, np.ones(window) / window, mode='valid')
    
    def save_training_summary(
        self,
        training_data: Dict[str, Any],
        filepath: str,
        experiment_name: str = "RL Experiment"
    ) -> None:
        """
        Save a comprehensive training summary to file.
        
        Args:
            training_data: Dictionary containing training statistics
            filepath: Path to save the summary
            experiment_name: Name of the experiment
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        summary = f"""
# {experiment_name} - Training Summary
Generated on: {timestamp}

## Performance Metrics
"""
        
        if 'episode_rewards' in training_data:
            rewards = training_data['episode_rewards']
            summary += f"""
### Reward Statistics
- Total Episodes: {len(rewards):,}
- Final 100 Episode Average: {np.mean(rewards[-100:]):.3f}
- Best Episode Reward: {np.max(rewards):.3f}
- Worst Episode Reward: {np.min(rewards):.3f}
- Overall Mean Reward: {np.mean(rewards):.3f}
- Overall Standard Deviation: {np.std(rewards):.3f}
- Median Reward: {np.median(rewards):.3f}
"""
        
        if 'episode_lengths' in training_data:
            lengths = training_data['episode_lengths']
            summary += f"""
### Episode Length Statistics
- Average Episode Length: {np.mean(lengths):.1f}
- Shortest Episode: {np.min(lengths)} steps
- Longest Episode: {np.max(lengths)} steps
- Standard Deviation: {np.std(lengths):.1f}
"""
        
        if 'success_rate' in training_data and training_data['success_rate']:
            final_success = training_data['success_rate'][-1]
            summary += f"""
### Success Metrics
- Final Success Rate: {final_success:.1%}
"""
        
        # Save to file
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            f.write(summary)
        
        print(f"Training summary saved to {filepath}")


# Convenience functions
def quick_plot_training(rewards: List[float], title: str = "Training Progress"):
    """Quick function to plot training progress."""
    visualizer = RLVisualizer()
    visualizer.plot_training_curve(rewards, title=title)


def quick_compare_experiments(experiments: Dict[str, List[float]], 
                            title: str = "Experiment Comparison"):
    """Quick function to compare multiple experiments."""
    visualizer = RLVisualizer()
    visualizer.plot_multiple_training_curves(experiments, title=title)


if __name__ == "__main__":
    # Example usage and testing
    np.random.seed(42)
    
    # Generate sample data
    episodes = 1000
    rewards1 = np.cumsum(np.random.normal(0.1, 1, episodes)) + np.random.normal(0, 0.1, episodes)
    rewards2 = np.cumsum(np.random.normal(0.05, 1, episodes)) + np.random.normal(0, 0.1, episodes)
    
    # Create visualizer
    viz = RLVisualizer()
    
    # Demo various plots
    print("Demonstrating visualization capabilities...")
    
    # Single training curve
    viz.plot_training_curve(rewards1, "Sample Training Curve")
    
    # Multiple training curves
    viz.plot_multiple_training_curves({
        "Algorithm A": rewards1,
        "Algorithm B": rewards2
    }, "Algorithm Comparison")
    
    # Reward distribution
    viz.plot_reward_distribution(rewards1, "Reward Distribution")
    
    print("Visualization demo completed!")
