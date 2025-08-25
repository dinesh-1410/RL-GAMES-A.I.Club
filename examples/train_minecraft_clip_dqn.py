"""
Example script for training Minecraft CLIP-Enhanced DQN agent.

This script demonstrates how to use the MinecraftCLIPDQNAgent to train
on Minecraft-like environments with multimodal observations.

Author: Dinesh Saggurthi
Affiliation: IIT Madras - A.I. Club Research Team
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.dqn.minecraft_clip_dqn import MinecraftCLIPDQNAgent, create_minecraft_env
import torch
import numpy as np
import matplotlib.pyplot as plt

def main():
    """Main training function."""
    print("Minecraft CLIP-DQN Training Example")
    print("=" * 50)
    
    # Create environment
    print("Creating Minecraft-like environment...")
    env = create_minecraft_env()
    
    # Environment parameters
    state_dim = 1024  # Feature dimension after processing
    action_dim = 7    # Number of possible actions
    
    # Create agent
    print("Initializing Minecraft CLIP-DQN agent...")
    agent = MinecraftCLIPDQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=0.0001,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        target_update=1000,
        memory_size=10000,
        batch_size=32
    )
    
    # Training parameters
    episodes = 200
    max_steps = 100
    save_path = "models/minecraft_clip_dqn.pth"
    
    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)
    
    print(f"Starting training for {episodes} episodes...")
    print(f"Max steps per episode: {max_steps}")
    print(f"Model will be saved to: {save_path}")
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
    ax1.set_title('Training Progress - Episode Rewards')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot moving average of rewards
    if len(agent.episode_rewards) >= 10:
        moving_avg = np.convolve(agent.episode_rewards, 
                                np.ones(10)/10, mode='valid')
        ax1.plot(range(9, len(agent.episode_rewards)), moving_avg, 
                color='red', linewidth=2, label='Moving Average (10 episodes)')
        ax1.legend()
    
    # Plot episode lengths
    ax2.plot(agent.episode_lengths, alpha=0.6, color='green', label='Episode Length')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Steps')
    ax2.set_title('Training Progress - Episode Lengths')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Plot moving average of lengths
    if len(agent.episode_lengths) >= 10:
        moving_avg = np.convolve(agent.episode_lengths, 
                                np.ones(10)/10, mode='valid')
        ax2.plot(range(9, len(agent.episode_lengths)), moving_avg, 
                color='red', linewidth=2, label='Moving Average (10 episodes)')
        ax2.legend()
    
    plt.tight_layout()
    
    # Save plot
    plot_path = "results/minecraft_clip_dqn_training.png"
    os.makedirs("results", exist_ok=True)
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Training plot saved to: {plot_path}")
    
    # Show plot
    plt.show()

def evaluate_agent(agent, env, num_episodes=10):
    """Evaluate the trained agent."""
    print(f"Evaluating agent over {num_episodes} episodes...")
    
    evaluation_rewards = []
    evaluation_lengths = []
    
    for episode in range(num_episodes):
        visual_obs, text_obs, spatial_obs = env.reset()
        episode_reward = 0
        episode_length = 0
        
        for step in range(100):  # Max 100 steps for evaluation
            # Preprocess observation
            visual_tensor, text, spatial_tensor = agent.preprocess_observation(
                visual_obs, text_obs, spatial_obs
            )
            
            # Get action (no exploration during evaluation)
            action = agent.q_network.get_action(
                visual_tensor.unsqueeze(0), text, spatial_tensor.unsqueeze(0), epsilon=0.0
            )
            
            # Take action
            next_visual_obs, next_text_obs, next_spatial_obs, reward, done, truncated, info = env.step(action)
            
            # Update observation
            visual_obs, text_obs, spatial_obs = next_visual_obs, next_text_obs, next_spatial_obs
            
            episode_reward += reward
            episode_length += 1
            
            if done or truncated:
                break
        
        evaluation_rewards.append(episode_reward)
        evaluation_lengths.append(episode_length)
        
        print(f"Evaluation Episode {episode + 1}: Reward = {episode_reward:.2f}, Length = {episode_length}")
    
    # Print evaluation summary
    avg_reward = np.mean(evaluation_rewards)
    avg_length = np.mean(evaluation_lengths)
    std_reward = np.std(evaluation_rewards)
    
    print("\nEvaluation Summary:")
    print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"Average Episode Length: {avg_length:.2f}")
    print(f"Best Episode Reward: {max(evaluation_rewards):.2f}")
    print(f"Worst Episode Reward: {min(evaluation_rewards):.2f}")

if __name__ == "__main__":
    main()
