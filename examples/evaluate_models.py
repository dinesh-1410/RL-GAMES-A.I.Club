#!/usr/bin/env python3
"""
Model evaluation script for trained RL agents.

This script can load and evaluate saved models from different algorithms,
compare their performance, and generate comprehensive evaluation reports.

Usage:
    python examples/evaluate_models.py --model-path results/dqn/model.pth --env BabyAI-GoToRedBallGrey-v0
    python examples/evaluate_models.py --compare results/dqn/model1.pth results/ppo/model2.pth
"""

import sys
import os
import argparse
import gymnasium as gym
import torch
import numpy as np
import json
from datetime import datetime
from typing import Dict, List, Any

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.dqn.clip_dqn import CLIPDQNAgent
from algorithms.ppo.clip_ppo import CLIPPPOAgent
from algorithms.q_learning.taxi_q import TaxiQAgent
from algorithms.q_learning.pendulum_q import DiscreteAgent
from utils.visualization import RLVisualizer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate Trained RL Models')
    
    # Model arguments
    parser.add_argument('--model-path', type=str,
                       help='Path to trained model file')
    parser.add_argument('--compare', type=str, nargs='+',
                       help='Paths to multiple models for comparison')
    parser.add_argument('--model-type', type=str, 
                       choices=['dqn', 'ppo', 'q_learning_taxi', 'q_learning_pendulum', 'auto'],
                       default='auto',
                       help='Type of model to load')
    
    # Environment arguments
    parser.add_argument('--env', type=str,
                       help='Environment name (auto-detect if not specified)')
    parser.add_argument('--render-mode', type=str, default='rgb_array',
                       help='Render mode for environment')
    
    # Evaluation arguments
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of evaluation episodes')
    parser.add_argument('--max-steps', type=int, default=1000,
                       help='Maximum steps per episode')
    parser.add_argument('--render', action='store_true',
                       help='Render episodes during evaluation')
    parser.add_argument('--record-video', action='store_true',
                       help='Record evaluation videos')
    
    # Analysis arguments
    parser.add_argument('--detailed-analysis', action='store_true',
                       help='Perform detailed performance analysis')
    parser.add_argument('--save-trajectories', action='store_true',
                       help='Save episode trajectories for analysis')
    
    # Technical arguments
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    # Output arguments
    parser.add_argument('--save-dir', type=str, default='results/evaluation',
                       help='Directory to save evaluation results')
    parser.add_argument('--no-plot', action='store_true',
                       help='Skip plotting results')
    
    return parser.parse_args()


def setup_device(device_arg: str):
    """Set up compute device."""
    if device_arg == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = device_arg
    
    print(f"Using device: {device}")
    return device


def detect_model_type(model_path: str) -> str:
    """Detect model type from file path or contents."""
    if model_path.endswith('.pkl'):
        if 'taxi' in model_path.lower():
            return 'q_learning_taxi'
        elif 'pendulum' in model_path.lower():
            return 'q_learning_pendulum'
        else:
            return 'q_learning_taxi'  # Default for .pkl files
    elif model_path.endswith('.pth'):
        if 'dqn' in model_path.lower():
            return 'dqn'
        elif 'ppo' in model_path.lower():
            return 'ppo'
        else:
            # Try to detect from model contents
            try:
                checkpoint = torch.load(model_path, map_location='cpu')
                if 'dqn_state_dict' in checkpoint:
                    return 'dqn'
                elif 'policy_state_dict' in checkpoint:
                    return 'ppo'
                else:
                    return 'dqn'  # Default
            except:
                return 'dqn'  # Default
    else:
        raise ValueError(f"Unsupported model file format: {model_path}")


def load_model_config(model_dir: str) -> Dict[str, Any]:
    """Load model configuration from directory."""
    config_path = os.path.join(model_dir, 'config.json')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    else:
        return {}


def create_agent_from_model(model_path: str, model_type: str, device: str):
    """Create and load agent from saved model."""
    model_dir = os.path.dirname(model_path)
    config = load_model_config(model_dir)
    
    if model_type == 'dqn':
        # Determine state and action dimensions
        state_dim = config.get('state_dim', 1025)
        action_dim = config.get('action_dim', 7)
        
        agent = CLIPDQNAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            lr=config.get('lr', 0.001),
            gamma=config.get('gamma', 0.99),
            device=device
        )
        agent.load_model(model_path)
        
    elif model_type == 'ppo':
        # Determine state and action dimensions
        state_dim = config.get('state_dim', 1536)
        action_dim = config.get('action_dim', 7)
        
        agent = CLIPPPOAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            lr=config.get('lr', 0.001),
            gamma=config.get('gamma', 0.99),
            device=device
        )
        agent.load_model(model_path)
        
    elif model_type == 'q_learning_taxi':
        # Create dummy environment for initialization
        env = gym.make("Taxi-v3")
        agent = TaxiQAgent(env)
        agent.load_model(model_path)
        env.close()
        
    elif model_type == 'q_learning_pendulum':
        # Create dummy environment for initialization
        env = gym.make("Pendulum-v1")
        agent = DiscreteAgent(
            env=env,
            discrete_state_size=config.get('discrete_state_size', [21, 21, 65]),
            discrete_action_space_size=config.get('discrete_action_size', 17)
        )
        agent.load_model(model_path)
        env.close()
        
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    return agent, config


def determine_environment(model_path: str, config: Dict[str, Any], env_arg: str = None) -> str:
    """Determine environment name from model or config."""
    if env_arg:
        return env_arg
    
    # Try to get from config
    if 'env' in config:
        return config['env']
    
    # Try to infer from model path
    if 'taxi' in model_path.lower():
        return "Taxi-v3"
    elif 'pendulum' in model_path.lower():
        return "Pendulum-v1"
    elif 'babyai' in model_path.lower():
        return "BabyAI-GoToRedBallGrey-v0"
    else:
        # Default based on model type
        model_type = detect_model_type(model_path)
        if model_type in ['dqn', 'ppo']:
            return "BabyAI-GoToRedBallGrey-v0"
        elif model_type == 'q_learning_taxi':
            return "Taxi-v3"
        elif model_type == 'q_learning_pendulum':
            return "Pendulum-v1"
        else:
            return "BabyAI-GoToRedBallGrey-v0"


def evaluate_single_model(
    agent, 
    env, 
    num_episodes: int, 
    max_steps: int,
    render: bool = False,
    save_trajectories: bool = False
) -> Dict[str, Any]:
    """Evaluate a single model and return detailed results."""
    
    print(f"Evaluating model for {num_episodes} episodes...")
    
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    trajectories = []
    
    for episode in range(num_episodes):
        observation, _ = env.reset()
        
        # Handle different observation types
        if hasattr(agent, 'preprocess_observation'):
            state = agent.preprocess_observation(observation)
        else:
            state = observation
        
        episode_reward = 0
        episode_length = 0
        trajectory = []
        
        for step in range(max_steps):
            # Select action based on agent type
            if hasattr(agent, 'select_action'):
                if hasattr(agent, 'epsilon'):
                    # DQN agent - set epsilon to 0 for evaluation
                    old_epsilon = agent.epsilon
                    agent.epsilon = 0
                    action = agent.select_action(state)
                    agent.epsilon = old_epsilon
                else:
                    # PPO agent
                    with torch.no_grad():
                        action_probs = agent.policy_network(state.unsqueeze(0))
                        action = action_probs.argmax().item()
            else:
                # Q-learning agent
                if hasattr(agent, 'get_discrete_state'):
                    discrete_state = agent.get_discrete_state(state)
                    action = agent.choose_action(discrete_state, training=False)
                else:
                    action = agent.choose_action(state, training=False)
            
            # Execute action
            next_observation, reward, done, truncated, info = env.step(action)
            done = done or truncated
            
            if render:
                env.render()
            
            # Store trajectory information
            if save_trajectories:
                trajectory.append({
                    'step': step,
                    'state': state if isinstance(state, (int, float)) else state.tolist() if hasattr(state, 'tolist') else str(state),
                    'action': int(action),
                    'reward': float(reward),
                    'done': bool(done)
                })
            
            # Update state
            if hasattr(agent, 'preprocess_observation'):
                state = agent.preprocess_observation(next_observation)
            else:
                state = next_observation
            
            episode_reward += reward
            episode_length += 1
            
            # Check for success (environment-specific)
            if reward > 0 and done:  # Simple success criterion
                success_count += 1
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        if save_trajectories:
            trajectories.append(trajectory)
        
        if (episode + 1) % 20 == 0:
            avg_reward = np.mean(episode_rewards[-20:])
            print(f"Episodes {episode-19:3d}-{episode+1:3d}: Avg Reward = {avg_reward:8.2f}")
    
    # Calculate statistics
    results = {
        'num_episodes': num_episodes,
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'mean_reward': float(np.mean(episode_rewards)),
        'std_reward': float(np.std(episode_rewards)),
        'min_reward': float(np.min(episode_rewards)),
        'max_reward': float(np.max(episode_rewards)),
        'median_reward': float(np.median(episode_rewards)),
        'mean_length': float(np.mean(episode_lengths)),
        'std_length': float(np.std(episode_lengths)),
        'success_rate': float(success_count / num_episodes),
        'trajectories': trajectories if save_trajectories else []
    }
    
    return results


def compare_models(model_results: Dict[str, Dict[str, Any]]) -> None:
    """Compare multiple models and print comparison table."""
    
    print("\\n" + "=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)
    
    # Create comparison table
    models = list(model_results.keys())
    metrics = ['mean_reward', 'std_reward', 'max_reward', 'min_reward', 'success_rate', 'mean_length']
    
    # Print header
    print(f"{'Metric':<15}", end='')
    for model in models:
        print(f"{model:<15}", end='')
    print()
    print("-" * (15 + 15 * len(models)))
    
    # Print metrics
    for metric in metrics:
        print(f"{metric:<15}", end='')
        for model in models:
            value = model_results[model][metric]
            if metric == 'success_rate':
                print(f"{value*100:13.1f}%", end='')
            else:
                print(f"{value:13.2f}", end='')
        print()
    
    # Find best model for each metric
    print("\\nBest Performance:")
    for metric in metrics:
        if metric in ['std_reward']:  # Lower is better
            best_model = min(models, key=lambda m: model_results[m][metric])
            best_value = model_results[best_model][metric]
        else:  # Higher is better
            best_model = max(models, key=lambda m: model_results[m][metric])
            best_value = model_results[best_model][metric]
        
        if metric == 'success_rate':
            print(f"  {metric}: {best_model} ({best_value*100:.1f}%)")
        else:
            print(f"  {metric}: {best_model} ({best_value:.2f})")


def create_evaluation_plots(results: Dict[str, Any], save_dir: str, model_name: str) -> None:
    """Create evaluation plots."""
    
    visualizer = RLVisualizer()
    plots_dir = os.path.join(save_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Reward distribution
    visualizer.plot_reward_distribution(
        results['episode_rewards'],
        title=f"Evaluation Reward Distribution - {model_name}",
        save_path=os.path.join(plots_dir, f"{model_name}_reward_distribution.png")
    )
    
    # Episode length analysis
    visualizer.plot_episode_length_analysis(
        results['episode_lengths'],
        title=f"Episode Length Analysis - {model_name}",
        window=min(50, len(results['episode_lengths']) // 4),
        save_path=os.path.join(plots_dir, f"{model_name}_episode_lengths.png")
    )


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    print("=" * 60)
    print("RL Model Evaluation Script")
    print("=" * 60)
    
    # Setup device
    device = setup_device(args.device)
    
    # Determine models to evaluate
    if args.compare:
        model_paths = args.compare
        comparison_mode = True
    elif args.model_path:
        model_paths = [args.model_path]
        comparison_mode = False
    else:
        print("Error: Must specify either --model-path or --compare")
        return
    
    print(f"Models to evaluate: {len(model_paths)}")
    for i, path in enumerate(model_paths):
        print(f"  {i+1}. {path}")
    
    # Create save directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(args.save_dir, f"evaluation_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\\nResults will be saved to: {save_dir}")
    
    # Evaluate each model
    model_results = {}
    
    for i, model_path in enumerate(model_paths):
        model_name = f"Model_{i+1}" if comparison_mode else "Model"
        
        print(f"\\n" + "=" * 60)
        print(f"EVALUATING {model_name.upper()}: {os.path.basename(model_path)}")
        print("=" * 60)
        
        try:
            # Detect model type
            model_type = detect_model_type(model_path) if args.model_type == 'auto' else args.model_type
            print(f"Model type: {model_type}")
            
            # Load model
            agent, config = create_agent_from_model(model_path, model_type, device)
            print("Model loaded successfully")
            
            # Setup environment
            env_name = determine_environment(model_path, config, args.env)
            print(f"Environment: {env_name}")
            
            env = gym.make(env_name, render_mode=args.render_mode)
            env.reset(seed=args.seed)
            
            # Evaluate model
            results = evaluate_single_model(
                agent=agent,
                env=env,
                num_episodes=args.episodes,
                max_steps=args.max_steps,
                render=args.render,
                save_trajectories=args.save_trajectories
            )
            
            # Store results
            model_results[model_name] = results
            
            # Print individual results
            print(f"\\nEvaluation Results for {model_name}:")
            print(f"  Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
            print(f"  Best Episode: {results['max_reward']:.2f}")
            print(f"  Worst Episode: {results['min_reward']:.2f}")
            print(f"  Success Rate: {results['success_rate']*100:.1f}%")
            print(f"  Mean Episode Length: {results['mean_length']:.1f} ± {results['std_length']:.1f}")
            
            # Save individual results
            with open(os.path.join(save_dir, f"{model_name}_results.json"), 'w') as f:
                # Convert numpy types for JSON serialization
                json_results = {}
                for key, value in results.items():
                    if key == 'trajectories':
                        json_results[key] = value
                    elif isinstance(value, list):
                        json_results[key] = [float(v) for v in value]
                    else:
                        json_results[key] = float(value) if isinstance(value, np.number) else value
                
                json.dump(json_results, f, indent=2)
            
            # Create plots
            if not args.no_plot:
                create_evaluation_plots(results, save_dir, model_name)
            
            env.close()
            
        except Exception as e:
            print(f"Failed to evaluate {model_path}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Comparison analysis
    if comparison_mode and len(model_results) > 1:
        compare_models(model_results)
        
        # Create comparison plots
        if not args.no_plot:
            visualizer = RLVisualizer()
            
            # Compare training curves (if available)
            reward_data = {name: results['episode_rewards'] 
                          for name, results in model_results.items()}
            
            visualizer.plot_multiple_training_curves(
                reward_data,
                title="Model Performance Comparison",
                window=min(20, args.episodes // 5),
                save_path=os.path.join(save_dir, "plots", "model_comparison.png")
            )
            
            # Create comparison report
            visualizer.create_comparison_report(
                {name: {'episode_rewards': results['episode_rewards']} 
                 for name, results in model_results.items()},
                save_dir=os.path.join(save_dir, "comparison_report")
            )
    
    # Save overall summary
    summary = {
        'evaluation_date': timestamp,
        'models_evaluated': len(model_results),
        'episodes_per_model': args.episodes,
        'model_results': {name: {k: v for k, v in results.items() if k != 'trajectories'} 
                         for name, results in model_results.items()}
    }
    
    with open(os.path.join(save_dir, "evaluation_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print("\\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)
    print(f"Results saved to: {save_dir}")
    print(f"Models evaluated: {len(model_results)}")
    print("Evaluation completed successfully!")


if __name__ == "__main__":
    main()
