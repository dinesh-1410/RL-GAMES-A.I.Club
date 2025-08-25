"""
RL Games: Deep Reinforcement Learning Algorithms with CLIP Integration

A comprehensive collection of Deep Reinforcement Learning algorithms 
including DQN, PPO, and Q-Learning with multimodal CLIP integration.

Author: Dinesh Saggurthi
"""

__version__ = "1.0.0"
__author__ = "Dinesh Saggurthi"
__email__ = "dineshsaggurthi@example.com"

# Import main classes for easy access
try:
    from algorithms.dqn.clip_dqn import CLIPDQNAgent
    from algorithms.ppo.clip_ppo import CLIPPPOAgent
    from algorithms.q_learning.taxi_q import TaxiQAgent
    from algorithms.q_learning.pendulum_q import DiscreteAgent
    from utils.visualization import RLVisualizer
    from utils.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
    
    __all__ = [
        "CLIPDQNAgent",
        "CLIPPPOAgent", 
        "TaxiQAgent",
        "DiscreteAgent",
        "RLVisualizer",
        "ReplayBuffer",
        "PrioritizedReplayBuffer"
    ]
except ImportError:
    # Handle missing dependencies gracefully
    __all__ = []
    pass
