# RL Games: Implementing Robust Reinforcement Learning Models to apply on Complex games like Minecraft

A comprehensive collection of Deep Reinforcement Learning algorithms implemented from scratch and applied to various OpenAI Gymnasium environments as part of my tenure as Research Team Member of Artificial Intelligence Club (A.I. Club) at Indian Institute of Technology Madras (IIT Madras)

## Project Overview

This repository contains implementations of state-of-the-art Deep Reinforcement Learning algorithms, including:

- **Deep Q-Network (DQN)** with experience replay and target networks
- **Proximal Policy Optimization (PPO)** with actor-critic architecture
- **Q-Learning** for discrete environments
- **CLIP-Enhanced RL** - Integration of Contrastive Language-Image Pre-Training with RL algorithms

##  Algorithms Implemented

### 1. Deep Q-Network (DQN)
- Experience replay buffer
- Target network stabilization
- Epsilon-greedy exploration
- Custom CNN feature extraction
- CLIP integration for multimodal environments
- **Minecraft CLIP-DQN**: 3D spatial reasoning with multimodal observations

### 2. Proximal Policy Optimization (PPO)
- Actor-Critic architecture
- Clipped surrogate objective
- Advantage function estimation
- CLIP model integration for vision-language tasks
- **Minecraft CLIP-PPO**: 3D spatial reasoning with multimodal observations

### 3. Q-Learning
- Tabular Q-learning for discrete environments
- Epsilon-greedy policy
- State and action space discretization
- Learning curve visualization

### 4. Object-Sensitive Reinforcement Learning
- **Object Detection**: Pre-trained Faster R-CNN for object proposals
- **Multi-head Attention**: Object-aware reasoning mechanisms
- **Object-Centric Policies**: Policies that consider object relationships
- **State-of-the-art Implementation**: Based on recent research papers

##  Environments Tested

### OpenAI Gymnasium Environments:
- **Pendulum-v1** - Continuous control task
- **Taxi-v3** - Discrete navigation and pickup/dropoff
- **CartPole** - Classic control problem
- **Mountain Car** - Sparse reward environment
- **Lunar Lander** - Rocket landing simulation
- **Bipedal Walker** - Locomotion task

### Vision-Language Environments:
- **BabyAI** - Grid world with language instructions
- **Car Racing** - Visual control with CNN encoders
- **Minecraft** - Complex 3D environment with CLIP integration

## Architecture Features

### Vision Encoders:
- **Custom CNN** - Lightweight convolutional architecture
- **VGG-Net** - Pre-trained feature extraction
- **ResNet** - Deep residual networks
- **CLIP ViT** - Vision Transformer from CLIP

### Multimodal Integration:
- **CLIP Model** - Joint vision-language understanding
- **Text Tokenization** - Mission/instruction processing
- **Feature Fusion** - Concatenated embeddings

## Project Structure

```
RL_Games/
├── algorithms/
│   ├── dqn/
│   │   ├── __init__.py
│   │   ├── clip_dqn.py              # CLIP-enhanced DQN for BabyAI
│   │   └── minecraft_clip_dqn.py    # CLIP-enhanced DQN for Minecraft
│   ├── ppo/
│   │   ├── __init__.py
│   │   ├── clip_ppo.py              # CLIP-enhanced PPO for BabyAI
│   │   └── minecraft_clip_ppo.py    # CLIP-enhanced PPO for Minecraft
│   ├── object_sensitive/
│   │   ├── __init__.py
│   │   └── object_sensitive_rl.py   # Object-Sensitive RL algorithms
│   └── q_learning/
│       ├── __init__.py
│       ├── pendulum_q.py            # Q-learning for Pendulum-v1
│       └── taxi_q.py               # Q-learning for Taxi-v3
├── utils/
│   ├── __init__.py
│   ├── visualization.py            # Plotting and visualization utilities
│   └── replay_buffer.py            # Experience replay buffer implementation
├── examples/
│   ├── __init__.py
│   ├── train_dqn.py                # DQN training example
│   ├── train_ppo.py                # PPO training example
│   ├── train_minecraft_clip_dqn.py # Minecraft CLIP-DQN training example
│   ├── train_object_sensitive_ppo.py # Object-Sensitive PPO training example
│   ├── train_q_learning.py         # Q-learning training example
│   └── evaluate_models.py          # Model evaluation script
├── requirements.txt               # Python dependencies
├── .gitignore                   # Git ignore file
├── __init__.py                  # Package initialization
└── README.md                    # This file
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/RL_Games.git
cd RL_Games

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install additional packages for specific environments:
```bash
# For BabyAI environments
pip install minigrid

# For CLIP integration
pip install git+https://github.com/openai/CLIP.git
```

##  Quick Start

### Training a DQN Agent on BabyAI:
```python
from algorithms.dqn.clip_dqn import CLIPDQNAgent
import gymnasium as gym

env = gym.make("BabyAI-GoToRedBallGrey-v0")
agent = CLIPDQNAgent(state_dim=1025, action_dim=7)
agent.train(env, episodes=1000)
```

### Training PPO with CLIP on BabyAI:
```python
from algorithms.ppo.clip_ppo import CLIPPPOAgent
import gymnasium as gym

env = gym.make("BabyAI-GoToRedBallGrey-v0")
agent = CLIPPPOAgent(state_dim=1536, action_dim=7)
agent.train(env, episodes=1000)
```

### Q-Learning on Discrete Environments:
```python
from algorithms.q_learning.taxi_q import TaxiQAgent
import gymnasium as gym

env = gym.make("Taxi-v3")
agent = TaxiQAgent(env)
agent.train(episodes=10000)
```

### Minecraft CLIP-DQN Training:
```python
from algorithms.dqn.minecraft_clip_dqn import MinecraftCLIPDQNAgent
from algorithms.dqn.minecraft_clip_dqn import create_minecraft_env

env = create_minecraft_env()
agent = MinecraftCLIPDQNAgent(state_dim=1024, action_dim=7)
agent.train(env, episodes=1000)
```

### Object-Sensitive PPO Training:
```python
from algorithms.object_sensitive.object_sensitive_rl import ObjectSensitivePPOAgent
from algorithms.object_sensitive.object_sensitive_rl import create_object_sensitive_env

env = create_object_sensitive_env()
agent = ObjectSensitivePPOAgent(state_dim=12288, action_dim=2, use_objects=True)
agent.train(env, episodes=1000)
```


## Experimental Setup

### Hyperparameters:
- **Learning Rate**: 0.001 (adaptive)
- **Discount Factor (γ)**: 0.99
- **Exploration (ε)**: 1.0 → 0.1 (decay)
- **Batch Size**: 32
- **Memory Buffer**: 10,000 transitions

### Training Configuration:
- **Episodes**: 1,000-50,000 (environment dependent)
- **Evaluation**: Every 100 episodes
- **Model Saving**: Best performance checkpoints


## References

1. Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. Nature, 518, 529–533.
2. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347.
3. Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. In Proceedings of the 38th International Conference on Machine Learning (ICML).
4. Chevalier-Boisvert, M., Willems, L., & Pal, S. (2019). BabyAI: A platform to study the sample efficiency of grounded language learning. In International Conference on Learning Representations (ICLR).
5. Yao, H., Zhang, Y., & Zhang, Z. (2022). Regional Attention Reinforcement Learning for Rapid Object Detection. Computers & Electrical Engineering, 102.


##  Author

**Dinesh Saggurthi**  
- Email: dinesh141004@gmail.com
- LinkedIn: htps://linkedin.com/in/dinesh-saggurthi-87b12326a

