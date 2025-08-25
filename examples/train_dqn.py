#!/usr/bin/env python3
"""
Example script for training a CLIP-enhanced DQN agent on BabyAI environment.

This script demonstrates how to:
1. Set up the environment
2. Initialize the CLIP-DQN agent
3. Train the agent
4. Evaluate performance
5. Save results and visualizations

Usage:
    python examples/train_dqn.py --episodes 1000 --env BabyAI-GoToRedBallGrey-v0
"""

import sys
import os
import argparse
import gymnasium as gym
import torch
import numpy as np
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.dqn.clip_dqn import CLIPDQNAgent
from utils.visualization import RLVisualizer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train CLIP-DQN Agent')
    
    # Environment arguments
    parser.add_argument('--env', type=str, default='BabyAI-GoToRedBallGrey-v0',
                       help='Environment name')
    parser.add_argument('--render-mode', type=str, default='rgb_array',
                       help='Render mode for environment')
    
    # Training arguments
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of training episodes')
    parser.add_argument('--max-steps', type=int, default=1000,
                       help='Maximum steps per episode')
    
    # Agent arguments
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='Discount factor')
    parser.add_argument('--epsilon', type=float, default=1.0,
                       help='Initial exploration rate')
    parser.add_argument('--epsilon-decay', type=float, default=0.995,
                       help='Exploration decay rate')
    parser.add_argument('--min-epsilon', type=float, default=0.1,
                       help='Minimum exploration rate')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--memory-size', type=int, default=10000,
                       help='Replay buffer size')
    parser.add_argument('--target-update', type=int, default=10,
                       help='Target network update frequency')
    
    # Technical arguments
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--use-custom-cnn', action='store_true',
                       help='Use custom CNN instead of CLIP for images')
    
    # Output arguments
    parser.add_argument('--save-dir', type=str, default='results/dqn',
                       help='Directory to save results')
    parser.add_argument('--save-interval', type=int, default=100,
                       help='Model save interval')
    parser.add_argument('--eval-episodes', type=int, default=100,
                       help='Number of evaluation episodes')
    parser.add_argument('--no-plot', action='store_true',
                       help='Skip plotting results')
    
    return parser.parse_args()


def setup_environment(env_name: str, render_mode: str, seed: int):
    """Set up the environment."""
    try:
        env = gym.make(env_name, render_mode=render_mode)
        env.reset(seed=seed)
        print(f"Successfully created environment: {env_name}")
        print(f"  Observation space: {env.observation_space}")
        print(f"  Action space: {env.action_space}")
        return env
    except Exception as e:
        print(f"Error creating environment {env_name}: {e}")
        print("Available environments:")
        # List some common environments
        common_envs = [
            "BabyAI-GoToRedBallGrey-v0",
            "BabyAI-GoToObjMazeS7-v0",
            "CartPole-v1",
            "LunarLander-v2"
        ]
        for env_name in common_envs:
            try:
                test_env = gym.make(env_name)
                print(f"  ✓ {env_name}")
                test_env.close()
            except:
                print(f"  ✗ {env_name}")
        sys.exit(1)


def setup_device(device_arg: str):
    """Set up compute device."""
    if device_arg == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = device_arg
    
    print(f"Using device: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    return device


def determine_state_dim(env, use_custom_cnn: bool):
    """Determine state dimension based on environment and CNN choice."""
    # This is environment-specific logic
    if "BabyAI" in str(env.spec.id):
        if use_custom_cnn:
            return 1025  # 512 (custom CNN) + 1 (direction) + 512 (CLIP text)
        else:
            return 1025  # 512 (CLIP image) + 1 (direction) + 512 (CLIP text)
    else:
        # For other environments, you might need different logic
        print("Warning: Unknown environment, using default state dimension")
        return 1025


def main():
    """Main training function."""
    args = parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    print("=" * 60)
    print("CLIP-DQN Training Script")
    print("=" * 60)
    print(f"Environment: {args.env}")
    print(f"Episodes: {args.episodes}")
    print(f"Random seed: {args.seed}")
    print("=" * 60)
    
    # Setup
    device = setup_device(args.device)
    env = setup_environment(args.env, args.render_mode, args.seed)
    
    # Determine state dimension
    state_dim = determine_state_dim(env, args.use_custom_cnn)
    action_dim = env.action_space.n
    
    print(f"\\nAgent Configuration:")
    print(f"  State dimension: {state_dim}")
    print(f"  Action dimension: {action_dim}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Memory size: {args.memory_size}")
    print(f"  Use custom CNN: {args.use_custom_cnn}")
    
    # Initialize agent
    agent = CLIPDQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=args.lr,
        gamma=args.gamma,
        epsilon=args.epsilon,
        epsilon_decay=args.epsilon_decay,
        min_epsilon=args.min_epsilon,
        batch_size=args.batch_size,
        memory_size=args.memory_size,
        target_update_interval=args.target_update,
        device=device,
        use_custom_cnn=args.use_custom_cnn
    )
    
    # Create save directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(args.save_dir, f"{args.env}_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(save_dir, "plots"), exist_ok=True)
    
    print(f"\\nResults will be saved to: {save_dir}")
    
    # Save configuration
    config = vars(args)
    config['state_dim'] = state_dim
    config['action_dim'] = action_dim
    config['device'] = device
    
    import json
    with open(os.path.join(save_dir, "config.json"), 'w') as f:
        json.dump(config, f, indent=2)
    
    # Training
    print("\\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    
    try:
        agent.train(
            env=env, 
            num_episodes=args.episodes,
            save_interval=args.save_interval
        )
        
        # Save final model
        final_model_path = os.path.join(save_dir, "models", "final_model.pth")
        agent.save_model(final_model_path)
        
        print("\\n" + "=" * 60)
        print("TRAINING COMPLETED")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\\nTraining interrupted by user")
        # Save current model
        interrupted_model_path = os.path.join(save_dir, "models", "interrupted_model.pth")
        agent.save_model(interrupted_model_path)
        print(f"Model saved to: {interrupted_model_path}")
    
    except Exception as e:
        print(f"\\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Evaluation
    print("\\n" + "=" * 60)
    print("EVALUATING AGENT")
    print("=" * 60)
    
    try:
        avg_reward = agent.evaluate(env, num_episodes=args.eval_episodes)
        
        # Save evaluation results
        eval_results = {
            'average_reward': float(avg_reward),
            'num_episodes': args.eval_episodes,
            'final_epsilon': float(agent.epsilon)
        }
        
        with open(os.path.join(save_dir, "evaluation.json"), 'w') as f:
            json.dump(eval_results, f, indent=2)
        
        print(f"\\nEvaluation completed. Average reward: {avg_reward:.2f}")
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
    
    # Visualization
    if not args.no_plot:
        print("\\n" + "=" * 60)
        print("GENERATING PLOTS")
        print("=" * 60)
        
        try:
            # Plot training statistics
            agent.plot_training_stats()
            
            # Save individual plots using visualizer
            visualizer = RLVisualizer()
            
            # Training curve
            visualizer.plot_training_curve(
                agent.training_stats['episode_rewards'],
                title=f"Training Curve - {args.env}",
                save_path=os.path.join(save_dir, "plots", "training_curve.png")
            )
            
            # Reward distribution
            visualizer.plot_reward_distribution(
                agent.training_stats['episode_rewards'],
                title=f"Reward Distribution - {args.env}",
                save_path=os.path.join(save_dir, "plots", "reward_distribution.png")
            )
            
            # Exploration curve
            if agent.training_stats['epsilon_values']:
                visualizer.plot_exploration_curve(
                    agent.training_stats['epsilon_values'],
                    title=f"Exploration Rate - {args.env}",
                    save_path=os.path.join(save_dir, "plots", "exploration_curve.png")
                )
            
            # Loss curves
            if agent.training_stats['losses']:
                visualizer.plot_loss_curves(
                    {'DQN Loss': agent.training_stats['losses']},
                    title=f"Loss Curves - {args.env}",
                    save_path=os.path.join(save_dir, "plots", "loss_curves.png")
                )
            
            # Comprehensive analysis
            visualizer.plot_comprehensive_analysis(
                agent.training_stats,
                title=f"Comprehensive Analysis - {args.env}",
                save_path=os.path.join(save_dir, "plots", "comprehensive_analysis.png")
            )
            
            # Save training summary
            visualizer.save_training_summary(
                agent.training_stats,
                os.path.join(save_dir, "training_summary.md"),
                f"CLIP-DQN on {args.env}"
            )
            
            print("Plots saved successfully!")
            
        except Exception as e:
            print(f"Plotting failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Final summary
    print("\\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    
    if agent.training_stats['episode_rewards']:
        final_100_avg = np.mean(agent.training_stats['episode_rewards'][-100:])
        best_episode = np.max(agent.training_stats['episode_rewards'])
        total_episodes = len(agent.training_stats['episode_rewards'])
        
        print(f"Total episodes: {total_episodes}")
        print(f"Final 100-episode average: {final_100_avg:.2f}")
        print(f"Best episode reward: {best_episode:.2f}")
        print(f"Final exploration rate: {agent.epsilon:.3f}")
    
    print(f"Results saved to: {save_dir}")
    print("Training completed successfully!")
    
    # Cleanup
    env.close()


if __name__ == "__main__":
    main()
