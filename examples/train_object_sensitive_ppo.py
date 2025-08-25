"""
Example script for training Object-Sensitive PPO agent.

This script demonstrates how to use the ObjectSensitivePPOAgent to train
on environments with rich visual observations and object detection.

Author: Dinesh Saggurthi
Affiliation: IIT Madras - A.I. Club Research Team
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.object_sensitive.object_sensitive_rl import ObjectSensitivePPOAgent, create_object_sensitive_env
import torch
import numpy as np
import matplotlib.pyplot as plt

def main():
    """Main training function."""
    print("Object-Sensitive PPO Training Example")
    print("=" * 50)
    
    # Create environment
    print("Creating object-sensitive environment...")
    env = create_object_sensitive_env()
    
    # Environment parameters
    state_dim = 64 * 64 * 3  # Flattened image dimensions
    action_dim = 2           # Number of possible actions
    
    # Create agent
    print("Initializing Object-Sensitive PPO agent...")
    agent = ObjectSensitivePPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=0.0003,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        target_kl=0.01,
        train_iters=80,
        batch_size=64,
        use_objects=True
    )
    
    # Training parameters
    episodes = 300
    max_steps = 100
    save_path = "models/object_sensitive_ppo.pth"
    
    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)
    
    print(f"Starting training for {episodes} episodes...")
    print(f"Max steps per episode: {max_steps}")
    print(f"Model will be saved to: {save_path}")
    print(f"Object detection enabled: {agent.use_objects}")
    print("-" * 50)
    
    # Train the agent
    try:
        agent.train(
            env=env,
            episodes=episodes,
            max_steps=max_steps,
            save_path=save_path
        )
        
        print("Training completed successfully!")
        
        # Plot training results
        plot_training_results(agent)
        
        # Evaluate the trained agent
        evaluate_agent(agent, env)
        
    except Exception as e:
        print(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()

def plot_training_results(agent):
    """Plot training results and learning curves."""
    print("Plotting training results...")
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot episode rewards
    ax1.plot(agent.episode_rewards, alpha=0.6, color='blue', label='Episode Reward')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Object-Sensitive PPO Training - Episode Rewards')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot moving average of rewards
    if len(agent.episode_rewards) >= 20:
        moving_avg = np.convolve(agent.episode_rewards, 
                                np.ones(20)/20, mode='valid')
        ax1.plot(range(19, len(agent.episode_rewards)), moving_avg, 
                color='red', linewidth=2, label='Moving Average (20 episodes)')
        ax1.legend()
    
    # Plot episode lengths
    ax2.plot(agent.episode_lengths, alpha=0.6, color='green', label='Episode Length')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Steps')
    ax2.set_title('Object-Sensitive PPO Training - Episode Lengths')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Plot moving average of lengths
    if len(agent.episode_lengths) >= 20:
        moving_avg = np.convolve(agent.episode_lengths, 
                                np.ones(20)/20, mode='valid')
        ax2.plot(range(19, len(agent.episode_lengths)), moving_avg, 
                color='red', linewidth=2, label='Moving Average (20 episodes)')
        ax2.legend()
    
    plt.tight_layout()
    
    # Save plot
    plot_path = "results/object_sensitive_ppo_training.png"
    os.makedirs("results", exist_ok=True)
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Training plot saved to: {plot_path}")
    
    # Show plot
    plt.show()

def evaluate_agent(agent, env, num_episodes=20):
    """Evaluate the trained agent."""
    print(f"\nEvaluating agent over {num_episodes} episodes...")
    print("-" * 50)
    
    evaluation_rewards = []
    evaluation_lengths = []
    
    for episode in range(num_episodes):
        obs = env.reset()
        episode_reward = 0
        episode_length = 0
        
        for step in range(100):  # Max 100 steps for evaluation
            # Preprocess observation
            visual_features, object_features = agent.preprocess_observation(obs)
            
            # Get action (no exploration during evaluation)
            action, _ = agent.get_action(visual_features, object_features)
            
            # Take action
            next_obs, reward, done, truncated, info = env.step(action)
            
            # Update observation
            obs = next_obs
            
            episode_reward += reward
            episode_length += 1
            
            if done or truncated:
                break
        
        evaluation_rewards.append(episode_reward)
        evaluation_lengths.append(episode_length)
        
        if (episode + 1) % 5 == 0:
            print(f"Evaluation Episode {episode + 1}: Reward = {episode_reward:.2f}, Length = {episode_length}")
    
    # Print evaluation summary
    avg_reward = np.mean(evaluation_rewards)
    avg_length = np.mean(evaluation_lengths)
    std_reward = np.std(evaluation_rewards)
    
    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"Average Episode Length: {avg_length:.2f}")
    print(f"Best Episode Reward: {max(evaluation_rewards):.2f}")
    print(f"Worst Episode Reward: {min(evaluation_rewards):.2f}")
    print(f"Reward Range: {max(evaluation_rewards) - min(evaluation_rewards):.2f}")
    
    # Performance analysis
    print("\nPerformance Analysis:")
    if avg_reward > 0:
        print("✓ Agent is learning to achieve positive rewards")
    else:
        print("✗ Agent is not achieving positive rewards")
    
    if std_reward < abs(avg_reward) * 0.5:
        print("✓ Agent shows consistent performance")
    else:
        print("✗ Agent shows inconsistent performance")
    
    # Save evaluation results
    evaluation_results = {
        'episode_rewards': evaluation_rewards,
        'episode_lengths': evaluation_lengths,
        'average_reward': avg_reward,
        'average_length': avg_length,
        'std_reward': std_reward,
        'best_reward': max(evaluation_rewards),
        'worst_reward': min(evaluation_rewards)
    }
    
    results_path = "results/object_sensitive_ppo_evaluation.json"
    os.makedirs("results", exist_ok=True)
    
    import json
    with open(results_path, 'w') as f:
        json.dump(evaluation_results, f, indent=2)
    
    print(f"\nEvaluation results saved to: {results_path}")

def compare_with_baseline(agent, env):
    """Compare object-sensitive agent with baseline (no object detection)."""
    print("\nComparing with baseline agent (no object detection)...")
    
    # Create baseline agent
    baseline_agent = ObjectSensitivePPOAgent(
        state_dim=64 * 64 * 3,
        action_dim=2,
        learning_rate=0.0003,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        use_objects=False  # No object detection
    )
    
    # Quick evaluation of baseline
    baseline_rewards = []
    for episode in range(10):
        obs = env.reset()
        episode_reward = 0
        
        for step in range(50):  # Shorter episodes for quick comparison
            visual_features, _ = baseline_agent.preprocess_observation(obs)
            action, _ = baseline_agent.get_action(visual_features, None)
            next_obs, reward, done, truncated, info = env.step(action)
            obs = next_obs
            episode_reward += reward
            if done or truncated:
                break
        
        baseline_rewards.append(episode_reward)
    
    baseline_avg = np.mean(baseline_rewards)
    print(f"Baseline agent average reward: {baseline_avg:.2f}")
    
    # Compare with object-sensitive agent
    if hasattr(agent, 'episode_rewards') and len(agent.episode_rewards) > 0:
        recent_rewards = agent.episode_rewards[-10:]
        object_sensitive_avg = np.mean(recent_rewards)
        print(f"Object-sensitive agent recent average: {object_sensitive_avg:.2f}")
        
        if object_sensitive_avg > baseline_avg:
            print("✓ Object-sensitive agent performs better than baseline")
        else:
            print("✗ Object-sensitive agent does not outperform baseline")

if __name__ == "__main__":
    main()
