#!/usr/bin/env python3
"""
Example script for training Q-Learning agents on discrete and continuous environments.

This script demonstrates how to:
1. Set up different environments (Taxi, Pendulum)
2. Initialize Q-Learning agents with appropriate discretization
3. Train the agents
4. Evaluate performance
5. Analyze and visualize Q-tables

Usage:
    python examples/train_q_learning.py --env taxi --episodes 10000
    python examples/train_q_learning.py --env pendulum --episodes 50000
"""

import sys
import os
import argparse
import gymnasium as gym
import numpy as np
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.q_learning.taxi_q import TaxiQAgent
from algorithms.q_learning.pendulum_q import DiscreteAgent
from utils.visualization import RLVisualizer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Q-Learning Agent')
    
    # Environment arguments
    parser.add_argument('--env', type=str, default='taxi',
                       choices=['taxi', 'pendulum'],
                       help='Environment to train on')
    
    # Training arguments
    parser.add_argument('--episodes', type=int, default=10000,
                       help='Number of training episodes')
    parser.add_argument('--max-steps', type=int, default=200,
                       help='Maximum steps per episode')
    
    # Q-Learning arguments
    parser.add_argument('--alpha', type=float, default=0.1,
                       help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.9,
                       help='Discount factor')
    parser.add_argument('--epsilon', type=float, default=1.0,
                       help='Initial exploration rate')
    parser.add_argument('--epsilon-decay', type=float, default=0.01,
                       help='Exploration decay rate')
    parser.add_argument('--min-epsilon', type=float, default=0.1,
                       help='Minimum exploration rate')
    
    # Pendulum-specific arguments
    parser.add_argument('--discrete-states', type=int, nargs=3, default=[21, 21, 65],
                       help='Discrete state space sizes for Pendulum [cos, sin, angular_velocity]')
    parser.add_argument('--discrete-actions', type=int, default=17,
                       help='Number of discrete actions for Pendulum')
    
    # Technical arguments
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    # Output arguments
    parser.add_argument('--save-dir', type=str, default='results/q_learning',
                       help='Directory to save results')
    parser.add_argument('--save-interval', type=int, default=1000,
                       help='Progress reporting interval')
    parser.add_argument('--eval-episodes', type=int, default=100,
                       help='Number of evaluation episodes')
    parser.add_argument('--no-plot', action='store_true',
                       help='Skip plotting results')
    parser.add_argument('--render-eval', action='store_true',
                       help='Render evaluation episodes')
    
    return parser.parse_args()


def setup_taxi_environment(seed: int):
    """Set up Taxi environment."""
    env = gym.make("Taxi-v3", render_mode="ansi")
    env.reset(seed=seed)
    print(f"Successfully created Taxi environment")
    print(f"  Observation space: {env.observation_space}")
    print(f"  Action space: {env.action_space}")
    return env


def setup_pendulum_environment(seed: int):
    """Set up Pendulum environment."""
    env = gym.make("Pendulum-v1")
    env.reset(seed=seed)
    print(f"Successfully created Pendulum environment")
    print(f"  Observation space: {env.observation_space}")
    print(f"  Action space: {env.action_space}")
    return env


def train_taxi_agent(args, env, save_dir):
    """Train Q-Learning agent on Taxi environment."""
    print("\\nInitializing Taxi Q-Learning Agent...")
    
    agent = TaxiQAgent(
        env=env,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=args.epsilon,
        epsilon_decay=args.epsilon_decay,
        min_epsilon=args.min_epsilon
    )
    
    print(f"\\nTraining Configuration:")
    print(f"  Episodes: {args.episodes}")
    print(f"  Max steps per episode: {args.max_steps}")
    print(f"  Learning rate: {args.alpha}")
    print(f"  Discount factor: {args.gamma}")
    print(f"  Exploration decay: {args.epsilon_decay}")
    
    # Train agent
    agent.train(
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        save_interval=args.save_interval,
        verbose=True
    )
    
    # Evaluate agent
    avg_reward, success_rate = agent.evaluate(
        num_episodes=args.eval_episodes,
        max_steps=args.max_steps,
        render=args.render_eval,
        verbose=True
    )
    
    # Analyze Q-table
    print("\\n" + "=" * 60)
    print("Q-TABLE ANALYSIS")
    print("=" * 60)
    analysis = agent.analyze_q_table()
    
    # Save results
    model_path = os.path.join(save_dir, "taxi_q_learning_model.pkl")
    agent.save_model(model_path)
    
    # Save evaluation results
    eval_results = {
        'average_reward': float(avg_reward),
        'success_rate': float(success_rate),
        'num_episodes': args.eval_episodes,
        'q_table_analysis': {k: float(v) if isinstance(v, (int, float, np.number)) else v 
                           for k, v in analysis.items() if k != 'action_preferences'}
    }
    
    import json
    with open(os.path.join(save_dir, "evaluation.json"), 'w') as f:
        json.dump(eval_results, f, indent=2)
    
    return agent, eval_results


def train_pendulum_agent(args, env, save_dir):
    """Train Q-Learning agent on Pendulum environment."""
    print("\\nInitializing Pendulum Q-Learning Agent...")
    
    agent = DiscreteAgent(
        env=env,
        discrete_state_size=args.discrete_states,
        discrete_action_space_size=args.discrete_actions,
        gamma=args.gamma,
        alpha=args.alpha,
        epsilon=args.epsilon,
        epsilon_decay=args.epsilon_decay,
        min_epsilon=args.min_epsilon
    )
    
    print(f"\\nTraining Configuration:")
    print(f"  Episodes: {args.episodes}")
    print(f"  Max steps per episode: {args.max_steps}")
    print(f"  Discrete state space: {args.discrete_states}")
    print(f"  Discrete action space: {args.discrete_actions}")
    print(f"  Learning rate: {args.alpha}")
    print(f"  Discount factor: {args.gamma}")
    print(f"  Exploration decay: {args.epsilon_decay}")
    
    # Train agent
    agent.train(
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        save_interval=args.save_interval,
        verbose=True
    )
    
    # Evaluate agent
    avg_reward = agent.evaluate(
        num_episodes=args.eval_episodes,
        max_steps=args.max_steps,
        render=args.render_eval,
        verbose=True
    )
    
    # Analyze Q-table
    print("\\n" + "=" * 60)
    print("Q-TABLE ANALYSIS")
    print("=" * 60)
    analysis = agent.analyze_q_table()
    
    # Save results
    model_path = os.path.join(save_dir, "pendulum_q_learning_model.pkl")
    agent.save_model(model_path)
    
    # Save evaluation results
    eval_results = {
        'average_reward': float(avg_reward),
        'num_episodes': args.eval_episodes,
        'discrete_state_size': args.discrete_states,
        'discrete_action_size': args.discrete_actions,
        'q_table_analysis': {k: float(v) if isinstance(v, (int, float, np.number)) else v 
                           for k, v in analysis.items()}
    }
    
    import json
    with open(os.path.join(save_dir, "evaluation.json"), 'w') as f:
        json.dump(eval_results, f, indent=2)
    
    return agent, eval_results


def create_visualizations(agent, args, save_dir):
    """Create visualizations for the trained agent."""
    print("\\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    plots_dir = os.path.join(save_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Plot training statistics
    agent.plot_training_stats()
    
    # Create individual plots using visualizer
    visualizer = RLVisualizer()
    
    # Training curve
    visualizer.plot_training_curve(
        agent.training_stats['episode_rewards'],
        title=f"Q-Learning Training Curve - {args.env.title()}",
        save_path=os.path.join(plots_dir, "training_curve.png")
    )
    
    # Reward distribution
    visualizer.plot_reward_distribution(
        agent.training_stats['episode_rewards'],
        title=f"Reward Distribution - {args.env.title()}",
        save_path=os.path.join(plots_dir, "reward_distribution.png")
    )
    
    # Exploration curve
    if agent.training_stats['epsilon_values']:
        visualizer.plot_exploration_curve(
            agent.training_stats['epsilon_values'],
            title=f"Exploration Rate - {args.env.title()}",
            save_path=os.path.join(plots_dir, "exploration_curve.png")
        )
    
    # Episode length analysis
    if agent.training_stats['episode_lengths']:
        visualizer.plot_episode_length_analysis(
            agent.training_stats['episode_lengths'],
            title=f"Episode Length Analysis - {args.env.title()}",
            save_path=os.path.join(plots_dir, "episode_length_analysis.png")
        )
    
    # Q-table heatmap (for Taxi)
    if args.env == 'taxi' and hasattr(agent, 'q_table'):
        action_names = ['South', 'North', 'East', 'West', 'Pickup', 'Dropoff']
        visualizer.plot_q_table_heatmap(
            agent.q_table,
            action_names=action_names,
            title="Taxi Q-Table Heatmap",
            save_path=os.path.join(plots_dir, "q_table_heatmap.png")
        )
        
        # Also create the agent's built-in visualization
        agent.visualize_q_table(save_path=os.path.join(plots_dir, "q_table_detailed.png"))
    
    # Comprehensive analysis
    visualizer.plot_comprehensive_analysis(
        agent.training_stats,
        title=f"Q-Learning Comprehensive Analysis - {args.env.title()}",
        save_path=os.path.join(plots_dir, "comprehensive_analysis.png")
    )
    
    # Save training summary
    visualizer.save_training_summary(
        agent.training_stats,
        os.path.join(save_dir, "training_summary.md"),
        f"Q-Learning on {args.env.title()}"
    )
    
    print("Visualizations saved successfully!")


def main():
    """Main training function."""
    args = parse_args()
    
    # Set random seeds
    np.random.seed(args.seed)
    
    print("=" * 60)
    print("Q-Learning Training Script")
    print("=" * 60)
    print(f"Environment: {args.env.title()}")
    print(f"Episodes: {args.episodes}")
    print(f"Random seed: {args.seed}")
    print("=" * 60)
    
    # Setup environment
    if args.env == 'taxi':
        env = setup_taxi_environment(args.seed)
    elif args.env == 'pendulum':
        env = setup_pendulum_environment(args.seed)
    else:
        raise ValueError(f"Unsupported environment: {args.env}")
    
    # Create save directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(args.save_dir, f"{args.env}_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\\nResults will be saved to: {save_dir}")
    
    # Save configuration
    config = vars(args)
    import json
    with open(os.path.join(save_dir, "config.json"), 'w') as f:
        json.dump(config, f, indent=2)
    
    # Training
    print("\\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    
    try:
        if args.env == 'taxi':
            agent, eval_results = train_taxi_agent(args, env, save_dir)
        elif args.env == 'pendulum':
            agent, eval_results = train_pendulum_agent(args, env, save_dir)
        
        print("\\n" + "=" * 60)
        print("TRAINING COMPLETED")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\\nTraining interrupted by user")
        return
    except Exception as e:
        print(f"\\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Visualization
    if not args.no_plot:
        try:
            create_visualizations(agent, args, save_dir)
        except Exception as e:
            print(f"Visualization failed: {e}")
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
        
        print(f"Environment: {args.env.title()}")
        print(f"Total episodes: {total_episodes}")
        print(f"Final 100-episode average: {final_100_avg:.2f}")
        print(f"Best episode reward: {best_episode:.2f}")
        
        if args.env == 'taxi' and 'success_rate' in eval_results:
            print(f"Final success rate: {eval_results['success_rate']:.1%}")
        
        print(f"Final exploration rate: {args.min_epsilon}")
    
    print(f"Results saved to: {save_dir}")
    print("Training completed successfully!")
    
    # Optional: demonstrate a few episodes
    if args.render_eval and args.env == 'taxi':
        print("\\n" + "=" * 60)
        print("DEMONSTRATION")
        print("=" * 60)
        
        print("Demonstrating trained agent on 3 episodes:")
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
    
    # Cleanup
    env.close()


if __name__ == "__main__":
    main()
