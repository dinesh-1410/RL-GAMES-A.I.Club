"""
Algorithms module for RL Games.

This module contains implementations of various reinforcement learning algorithms:
- Deep Q-Network (DQN) with CLIP integration
- Proximal Policy Optimization (PPO) with CLIP integration  
- Q-Learning for discrete and continuous environments
- Object-Sensitive Reinforcement Learning algorithms
- Minecraft CLIP-enhanced algorithms
"""

try:
    from .dqn.clip_dqn import CLIPDQNAgent
    from .dqn.minecraft_clip_dqn import MinecraftCLIPDQNAgent
    from .ppo.clip_ppo import CLIPPPOAgent
    from .ppo.minecraft_clip_ppo import MinecraftCLIPPPOAgent
    from .q_learning.taxi_q import TaxiQAgent
    from .q_learning.pendulum_q import DiscreteAgent
    from .object_sensitive.object_sensitive_rl import ObjectSensitivePPOAgent
    
    __all__ = [
        "CLIPDQNAgent",
        "MinecraftCLIPDQNAgent",
        "CLIPPPOAgent",
        "MinecraftCLIPPPOAgent",
        "TaxiQAgent", 
        "DiscreteAgent",
        "ObjectSensitivePPOAgent"
    ]
except ImportError:
    __all__ = []
    pass
