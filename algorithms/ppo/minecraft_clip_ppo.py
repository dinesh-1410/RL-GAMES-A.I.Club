"""
Minecraft CLIP-Enhanced PPO Implementation

This module implements a Proximal Policy Optimization (PPO) agent enhanced with CLIP
for solving Minecraft-like 3D environments with multimodal observations
including visual, text, and spatial information.

Author: Dinesh Saggurthi
Affiliation: IIT Madras - A.I. Club Research Team
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import gymnasium as gym
from typing import Dict, List, Tuple, Optional, Union
import clip
from transformers import GPT2Tokenizer, GPT2Model
import cv2
from PIL import Image
import random
from collections import deque
import json
import os
from torch.distributions import Categorical, Normal

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MinecraftCNN(nn.Module):
    """
    Custom CNN architecture for Minecraft 3D environment observations.
    Designed to handle 3D spatial information and extract relevant features.
    """
    
    def __init__(self, input_channels: int = 3, output_dim: int = 512):
        super(MinecraftCNN, self).__init__()
        
        # 3D Convolutional layers for spatial feature extraction
        self.conv3d_1 = nn.Conv3d(input_channels, 32, kernel_size=(3, 3, 3), padding=1)
        self.conv3d_2 = nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=1)
        self.conv3d_2_bn = nn.BatchNorm3d(64)
        
        # 2D Convolutional layers for 2D projections
        self.conv2d_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv2d_2 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.conv2d_3 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        
        # Spatial attention mechanism
        self.spatial_attention = nn.MultiheadAttention(512, num_heads=8, batch_first=True)
        
        # Global average pooling and final layers
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, output_dim)
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, channels, depth, height, width)
        batch_size = x.size(0)
        
        # 3D convolution for spatial understanding
        x = F.relu(self.conv3d_1(x))
        x = F.relu(self.conv3d_2_bn(self.conv3d_2(x)))
        
        # Convert to 2D by taking max projection across depth
        x = torch.max(x, dim=2)[0]  # Shape: (batch_size, 64, height, width)
        
        # 2D convolutions for feature extraction
        x = F.relu(self.conv2d_1(x))
        x = F.relu(self.conv2d_2(x))
        x = F.relu(self.conv2d_3(x))
        
        # Spatial attention
        spatial_features = x.view(batch_size, 512, -1).transpose(1, 2)  # (batch_size, H*W, 512)
        attended_features, _ = self.spatial_attention(spatial_features, spatial_features, spatial_features)
        
        # Global pooling
        x = self.global_pool(x)
        x = x.view(batch_size, -1)
        
        # Final classification
        x = self.dropout(x)
        x = self.fc(x)
        
        return x

class PolicyNetwork(nn.Module):
    """
    Policy network for PPO agent in Minecraft environments.
    Outputs action probabilities for discrete actions.
    """
    
    def __init__(self, 
                 state_dim: int,
                 action_dim: int,
                 hidden_dim: int = 512,
                 clip_model_name: str = "ViT-B/32"):
        super(PolicyNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # Load CLIP model
        self.clip_model, self.clip_preprocess = clip.load(clip_model_name, device=device)
        
        # Load GPT-2 for text processing
        self.gpt2_tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.gpt2_model = GPT2Model.from_pretrained('gpt2')
        
        # Custom CNN for 3D visual features
        self.minecraft_cnn = MinecraftCNN(input_channels=3, output_dim=512)
        
        # Feature fusion layers
        self.feature_fusion = nn.Sequential(
            nn.Linear(1024 + 512 + 768, hidden_dim),  # CLIP + CNN + GPT-2
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Policy head
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )
        
    def forward(self, 
                visual_state: torch.Tensor,
                text_instruction: str,
                spatial_info: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the policy network.
        
        Args:
            visual_state: 3D visual observation (batch_size, channels, depth, height, width)
            text_instruction: Natural language instruction
            spatial_info: Spatial coordinates and orientation (batch_size, spatial_features)
        """
        batch_size = visual_state.size(0)
        
        # Process visual state through custom CNN
        visual_features = self.minecraft_cnn(visual_state)  # (batch_size, 512)
        
        # Process text instruction through CLIP
        text_tokens = clip.tokenize([text_instruction]).to(device)
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_tokens)  # (1, 512)
        text_features = text_features.expand(batch_size, -1)  # (batch_size, 512)
        
        # Process text through GPT-2 for additional language understanding
        gpt2_tokens = self.gpt2_tokenizer(text_instruction, return_tensors='pt', padding=True, truncation=True)
        gpt2_tokens = {k: v.to(device) for k, v in gpt2_tokens.items()}
        
        with torch.no_grad():
            gpt2_output = self.gpt2_model(**gpt2_tokens)
        gpt2_features = gpt2_output.last_hidden_state.mean(dim=1)  # (1, 768)
        gpt2_features = gpt2_features.expand(batch_size, -1)  # (batch_size, 768)
        
        # Concatenate all features
        combined_features = torch.cat([visual_features, text_features, gpt2_features], dim=1)
        
        # Feature fusion
        fused_features = self.feature_fusion(combined_features)
        
        # Policy output
        action_logits = self.policy_head(fused_features)
        
        return action_logits
    
    def get_action(self, 
                   visual_state: torch.Tensor,
                   text_instruction: str,
                   spatial_info: torch.Tensor) -> Tuple[int, torch.Tensor]:
        """Get action and log probability."""
        action_logits = self.forward(visual_state, text_instruction, spatial_info)
        action_probs = F.softmax(action_logits, dim=-1)
        action_dist = Categorical(action_probs)
        action = action_dist.sample()
        log_prob = action_dist.log_prob(action)
        
        return action.item(), log_prob

class ValueNetwork(nn.Module):
    """
    Value network for PPO agent in Minecraft environments.
    Estimates state values for advantage calculation.
    """
    
    def __init__(self, 
                 state_dim: int,
                 hidden_dim: int = 512,
                 clip_model_name: str = "ViT-B/32"):
        super(ValueNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        
        # Load CLIP model
        self.clip_model, self.clip_preprocess = clip.load(clip_model_name, device=device)
        
        # Load GPT-2 for text processing
        self.gpt2_tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.gpt2_model = GPT2Model.from_pretrained('gpt2')
        
        # Custom CNN for 3D visual features
        self.minecraft_cnn = MinecraftCNN(input_channels=3, output_dim=512)
        
        # Feature fusion layers
        self.feature_fusion = nn.Sequential(
            nn.Linear(1024 + 512 + 768, hidden_dim),  # CLIP + CNN + GPT-2
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(self, 
                visual_state: torch.Tensor,
                text_instruction: str,
                spatial_info: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the value network.
        
        Args:
            visual_state: 3D visual observation (batch_size, channels, depth, height, width)
            text_instruction: Natural language instruction
            spatial_info: Spatial coordinates and orientation (batch_size, spatial_features)
        """
        batch_size = visual_state.size(0)
        
        # Process visual state through custom CNN
        visual_features = self.minecraft_cnn(visual_state)  # (batch_size, 512)
        
        # Process text instruction through CLIP
        text_tokens = clip.tokenize([text_instruction]).to(device)
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_tokens)  # (1, 512)
        text_features = text_features.expand(batch_size, -1)  # (batch_size, 512)
        
        # Process text through GPT-2 for additional language understanding
        gpt2_tokens = self.gpt2_tokenizer(text_instruction, return_tensors='pt', padding=True, truncation=True)
        gpt2_tokens = {k: v.to(device) for k, v in gpt2_tokens.items()}
        
        with torch.no_grad():
            gpt2_output = self.gpt2_model(**gpt2_tokens)
        gpt2_features = gpt2_output.last_hidden_state.mean(dim=1)  # (1, 768)
        gpt2_features = gpt2_features.expand(batch_size, -1)  # (batch_size, 768)
        
        # Concatenate all features
        combined_features = torch.cat([visual_features, text_features, gpt2_features], dim=1)
        
        # Feature fusion
        fused_features = self.feature_fusion(combined_features)
        
        # Value output
        value = self.value_head(fused_features)
        
        return value

class MinecraftCLIPPPOAgent:
    """
    CLIP-enhanced PPO agent for Minecraft environments.
    Handles multimodal observations and complex 3D spatial reasoning.
    """
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 learning_rate: float = 0.0003,
                 gamma: float = 0.99,
                 gae_lambda: float = 0.95,
                 clip_ratio: float = 0.2,
                 value_coef: float = 0.5,
                 entropy_coef: float = 0.01,
                 max_grad_norm: float = 0.5,
                 target_kl: float = 0.01,
                 train_iters: int = 80,
                 batch_size: int = 64):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl
        self.train_iters = train_iters
        self.batch_size = batch_size
        
        # Networks
        self.policy_network = PolicyNetwork(state_dim, action_dim).to(device)
        self.value_network = ValueNetwork(state_dim).to(device)
        
        # Optimizers
        self.policy_optimizer = optim.Adam(self.policy_network.parameters(), lr=learning_rate)
        self.value_optimizer = optim.Adam(self.value_network.parameters(), lr=learning_rate)
        
        # Training variables
        self.episode_rewards = []
        self.episode_lengths = []
        
    def preprocess_observation(self, 
                              visual_obs: np.ndarray,
                              text_instruction: str,
                              spatial_info: np.ndarray) -> Tuple[torch.Tensor, str, torch.Tensor]:
        """
        Preprocess multimodal observation for the network.
        
        Args:
            visual_obs: Raw visual observation (H, W, C) or (D, H, W, C)
            text_instruction: Natural language instruction
            spatial_info: Spatial coordinates and orientation
            
        Returns:
            Preprocessed tensors ready for network input
        """
        # Handle different visual input formats
        if len(visual_obs.shape) == 3:  # (H, W, C)
            # Convert to 3D by adding depth dimension
            visual_obs = np.expand_dims(visual_obs, axis=0)  # (1, H, W, C)
        
        # Normalize and convert to tensor
        visual_tensor = torch.FloatTensor(visual_obs).to(device)
        visual_tensor = visual_tensor.permute(0, 3, 1, 2)  # (D, C, H, W)
        
        # Normalize spatial information
        spatial_tensor = torch.FloatTensor(spatial_info).to(device)
        
        return visual_tensor, text_instruction, spatial_tensor
    
    def compute_gae(self, rewards: List[float], values: List[float], dones: List[bool]) -> List[float]:
        """Compute Generalized Advantage Estimation."""
        advantages = []
        gae = 0
        
        for i in reversed(range(len(rewards))):
            if i == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[i + 1]
            
            delta = rewards[i] + self.gamma * next_value * (1 - dones[i]) - values[i]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[i]) * gae
            advantages.insert(0, gae)
        
        return advantages
    
    def train_step(self, 
                   visual_states: torch.Tensor,
                   text_instructions: List[str],
                   spatial_infos: torch.Tensor,
                   actions: torch.Tensor,
                   old_log_probs: torch.Tensor,
                   advantages: torch.Tensor,
                   returns: torch.Tensor) -> Dict[str, float]:
        """Perform one PPO training step."""
        
        # Policy loss
        action_logits = self.policy_network(visual_states, text_instructions[0], spatial_infos)
        action_probs = F.softmax(action_logits, dim=-1)
        action_dist = Categorical(action_probs)
        log_probs = action_dist.log_prob(actions)
        
        ratio = torch.exp(log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # Value loss
        values = self.value_network(visual_states, text_instructions[0], spatial_infos).squeeze()
        value_loss = F.mse_loss(values, returns)
        
        # Entropy loss
        entropy = action_dist.entropy().mean()
        entropy_loss = -entropy
        
        # Total loss
        total_loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
        
        # Backward pass for policy
        self.policy_optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), self.max_grad_norm)
        self.policy_optimizer.step()
        
        # Backward pass for value
        self.value_optimizer.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value_network.parameters(), self.max_grad_norm)
        self.value_optimizer.step()
        
        # Compute KL divergence
        with torch.no_grad():
            kl_div = (old_log_probs - log_probs).mean()
        
        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy_loss': entropy_loss.item(),
            'total_loss': total_loss.item(),
            'kl_div': kl_div.item()
        }
    
    def train(self, 
              env: gym.Env,
              episodes: int = 1000,
              max_steps: int = 1000,
              save_path: str = "minecraft_clip_ppo.pth"):
        """Train the agent using PPO."""
        print(f"Starting PPO training for {episodes} episodes...")
        
        for episode in range(episodes):
            # Collect episode data
            episode_data = {
                'visual_states': [],
                'text_instructions': [],
                'spatial_infos': [],
                'actions': [],
                'rewards': [],
                'log_probs': [],
                'values': [],
                'dones': []
            }
            
            visual_obs, text_obs, spatial_obs = env.reset()
            episode_reward = 0
            episode_length = 0
            
            for step in range(max_steps):
                # Preprocess observation
                visual_tensor, text, spatial_tensor = self.preprocess_observation(
                    visual_obs, text_obs, spatial_obs
                )
                
                # Get action and log probability
                action, log_prob = self.policy_network.get_action(
                    visual_tensor.unsqueeze(0), text, spatial_tensor.unsqueeze(0)
                )
                
                # Get value estimate
                with torch.no_grad():
                    value = self.value_network(
                        visual_tensor.unsqueeze(0), text, spatial_tensor.unsqueeze(0)
                    ).item()
                
                # Take action
                next_visual_obs, next_text_obs, next_spatial_obs, reward, done, truncated, info = env.step(action)
                
                # Store transition
                episode_data['visual_states'].append(visual_tensor)
                episode_data['text_instructions'].append(text)
                episode_data['spatial_infos'].append(spatial_tensor)
                episode_data['actions'].append(action)
                episode_data['rewards'].append(reward)
                episode_data['log_probs'].append(log_prob.item())
                episode_data['values'].append(value)
                episode_data['dones'].append(done)
                
                # Update observation
                visual_obs, text_obs, spatial_obs = next_visual_obs, next_text_obs, next_spatial_obs
                
                episode_reward += reward
                episode_length += 1
                
                if done or truncated:
                    break
            
            # Compute advantages and returns
            advantages = self.compute_gae(
                episode_data['rewards'],
                episode_data['values'],
                episode_data['dones']
            )
            
            returns = [adv + val for adv, val in zip(advantages, episode_data['values'])]
            
            # Convert to tensors
            visual_states = torch.stack(episode_data['visual_states'])
            text_instructions = episode_data['text_instructions']
            spatial_infos = torch.stack(episode_data['spatial_infos'])
            actions = torch.LongTensor(episode_data['actions']).to(device)
            old_log_probs = torch.FloatTensor(episode_data['log_probs']).to(device)
            advantages = torch.FloatTensor(advantages).to(device)
            returns = torch.FloatTensor(returns).to(device)
            
            # PPO training iterations
            for _ in range(self.train_iters):
                # Sample mini-batches
                indices = torch.randperm(len(visual_states))
                
                for start_idx in range(0, len(visual_states), self.batch_size):
                    end_idx = start_idx + self.batch_size
                    batch_indices = indices[start_idx:end_idx]
                    
                    batch_visual_states = visual_states[batch_indices]
                    batch_text_instructions = [text_instructions[i] for i in batch_indices]
                    batch_spatial_infos = spatial_infos[batch_indices]
                    batch_actions = actions[batch_indices]
                    batch_old_log_probs = old_log_probs[batch_indices]
                    batch_advantages = advantages[batch_indices]
                    batch_returns = returns[batch_indices]
                    
                    # Training step
                    loss_info = self.train_step(
                        batch_visual_states,
                        batch_text_instructions,
                        batch_spatial_infos,
                        batch_actions,
                        batch_old_log_probs,
                        batch_advantages,
                        batch_returns
                    )
                    
                    # Early stopping if KL divergence is too high
                    if loss_info['kl_div'] > self.target_kl:
                        break
            
            # Store episode statistics
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            
            # Print progress
            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(self.episode_rewards[-100:])
                avg_length = np.mean(self.episode_lengths[-100:])
                print(f"Episode {episode + 1}/{episodes} - "
                      f"Avg Reward: {avg_reward:.2f} - "
                      f"Avg Length: {avg_length:.2f}")
            
            # Save model periodically
            if (episode + 1) % 500 == 0:
                self.save_model(save_path)
        
        print("PPO training completed!")
        self.save_model(save_path)
    
    def save_model(self, path: str):
        """Save the trained model."""
        torch.save({
            'policy_network_state_dict': self.policy_network.state_dict(),
            'value_network_state_dict': self.value_network.state_dict(),
            'policy_optimizer_state_dict': self.policy_optimizer.state_dict(),
            'value_optimizer_state_dict': self.value_optimizer.state_dict(),
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths
        }, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load a trained model."""
        checkpoint = torch.load(path, map_location=device)
        self.policy_network.load_state_dict(checkpoint['policy_network_state_dict'])
        self.value_network.load_state_dict(checkpoint['value_network_state_dict'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])
        self.value_optimizer.load_state_dict(checkpoint['value_optimizer_state_dict'])
        self.episode_rewards = checkpoint['episode_rewards']
        self.episode_lengths = checkpoint['episode_lengths']
        print(f"Model loaded from {path}")

def create_minecraft_env(env_name: str = "Minecraft-v0"):
    """
    Create a Minecraft-like environment.
    This is a placeholder for actual Minecraft environment integration.
    """
    # For now, we'll create a mock environment
    # In practice, you would integrate with MineRL or similar
    
    class MockMinecraftEnv:
        def __init__(self):
            self.action_space = gym.spaces.Discrete(7)  # Basic actions
            self.observation_space = gym.spaces.Dict({
                'visual': gym.spaces.Box(low=0, high=255, shape=(64, 64, 3), dtype=np.uint8),
                'text': gym.spaces.Text(max_length=100),
                'spatial': gym.spaces.Box(low=-10, high=10, shape=(6,), dtype=np.float32)
            })
            self.step_count = 0
            
        def reset(self):
            self.step_count = 0
            visual_obs = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
            text_obs = "Find the diamond block"
            spatial_obs = np.random.uniform(-5, 5, (6,)).astype(np.float32)
            return visual_obs, text_obs, spatial_obs
            
        def step(self, action):
            self.step_count += 1
            reward = np.random.uniform(-1, 1)
            done = self.step_count >= 100
            truncated = False
            
            next_visual_obs = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
            next_text_obs = "Find the diamond block"
            next_spatial_obs = np.random.uniform(-5, 5, (6,)).astype(np.float32)
            
            return next_visual_obs, next_text_obs, next_spatial_obs, reward, done, truncated, {}
    
    return MockMinecraftEnv()

if __name__ == "__main__":
    # Example usage
    env = create_minecraft_env()
    
    # Create agent
    agent = MinecraftCLIPPPOAgent(
        state_dim=1024,
        action_dim=7,
        learning_rate=0.0003,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        value_coef=0.5,
        entropy_coef=0.01
    )
    
    # Train agent
    agent.train(env, episodes=100, max_steps=100)
    
    print("Minecraft CLIP-PPO training completed!")
