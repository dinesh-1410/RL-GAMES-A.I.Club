"""
Minecraft CLIP-Enhanced DQN Implementation

This module implements a Deep Q-Network (DQN) agent enhanced with CLIP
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

class MinecraftCLIPDQN(nn.Module):
    """
    CLIP-enhanced DQN network for Minecraft environments.
    Combines visual features from custom CNN with CLIP embeddings
    and spatial information for comprehensive state representation.
    """
    
    def __init__(self, 
                 state_dim: int,
                 action_dim: int,
                 hidden_dim: int = 512,
                 clip_model_name: str = "ViT-B/32"):
        super(MinecraftCLIPDQN, self).__init__()
        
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
        
        # Q-value prediction head
        self.q_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )
        
        # Value function head for dueling architecture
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
        Forward pass through the network.
        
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
        
        # Dueling architecture
        advantage = self.q_head(fused_features)
        value = self.value_head(fused_features)
        
        # Combine advantage and value
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        return q_values
    
    def get_action(self, 
                   visual_state: torch.Tensor,
                   text_instruction: str,
                   spatial_info: torch.Tensor,
                   epsilon: float = 0.1) -> int:
        """Get action using epsilon-greedy policy."""
        if random.random() < epsilon:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            q_values = self.forward(visual_state, text_instruction, spatial_info)
            return q_values.argmax(dim=1).item()

class MinecraftReplayBuffer:
    """Experience replay buffer for Minecraft environment transitions."""
    
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
        
    def push(self, 
             visual_state: torch.Tensor,
             text_instruction: str,
             spatial_info: torch.Tensor,
             action: int,
             reward: float,
             next_visual_state: torch.Tensor,
             next_text_instruction: str,
             next_spatial_info: torch.Tensor,
             done: bool):
        """Store transition in buffer."""
        self.buffer.append({
            'visual_state': visual_state,
            'text_instruction': text_instruction,
            'spatial_info': spatial_info,
            'action': action,
            'reward': reward,
            'next_visual_state': next_visual_state,
            'next_text_instruction': next_text_instruction,
            'next_spatial_info': next_spatial_info,
            'done': done
        })
    
    def sample(self, batch_size: int) -> List[Dict]:
        """Sample batch of transitions."""
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))
    
    def __len__(self) -> int:
        return len(self.buffer)

class MinecraftCLIPDQNAgent:
    """
    CLIP-enhanced DQN agent for Minecraft environments.
    Handles multimodal observations and complex 3D spatial reasoning.
    """
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 learning_rate: float = 0.0001,
                 gamma: float = 0.99,
                 epsilon: float = 1.0,
                 epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995,
                 target_update: int = 1000,
                 memory_size: int = 10000,
                 batch_size: int = 32):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.target_update = target_update
        self.batch_size = batch_size
        
        # Networks
        self.q_network = MinecraftCLIPDQN(state_dim, action_dim).to(device)
        self.target_network = MinecraftCLIPDQN(state_dim, action_dim).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.memory = MinecraftReplayBuffer(memory_size)
        
        # Training variables
        self.step_count = 0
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
    
    def store_transition(self, 
                        visual_state: np.ndarray,
                        text_instruction: str,
                        spatial_info: np.ndarray,
                        action: int,
                        reward: float,
                        next_visual_state: np.ndarray,
                        next_text_instruction: str,
                        next_spatial_info: np.ndarray,
                        done: bool):
        """Store transition in replay buffer."""
        # Preprocess observations
        visual_tensor, text, spatial_tensor = self.preprocess_observation(
            visual_state, text_instruction, spatial_info
        )
        next_visual_tensor, next_text, next_spatial_tensor = self.preprocess_observation(
            next_visual_state, next_text_instruction, next_spatial_info
        )
        
        # Store in buffer
        self.memory.push(
            visual_tensor, text, spatial_tensor, action, reward,
            next_visual_tensor, next_text, next_spatial_tensor, done
        )
    
    def train_step(self) -> float:
        """Perform one training step."""
        if len(self.memory) < self.batch_size:
            return 0.0
        
        # Sample batch
        batch = self.memory.sample(self.batch_size)
        
        # Prepare batch data
        visual_states = torch.stack([t['visual_state'] for t in batch])
        text_instructions = [t['text_instruction'] for t in batch]
        spatial_infos = torch.stack([t['spatial_info'] for t in batch])
        actions = torch.LongTensor([t['action'] for t in batch]).to(device)
        rewards = torch.FloatTensor([t['reward'] for t in batch]).to(device)
        next_visual_states = torch.stack([t['next_visual_state'] for t in batch])
        next_text_instructions = [t['next_text_instruction'] for t in batch]
        next_spatial_infos = torch.stack([t['next_spatial_info'] for t in batch])
        dones = torch.BoolTensor([t['done'] for t in batch]).to(device)
        
        # Current Q-values
        current_q_values = self.q_network(visual_states, text_instructions[0], spatial_infos)
        current_q_values = current_q_values.gather(1, actions.unsqueeze(1))
        
        # Next Q-values from target network
        with torch.no_grad():
            next_q_values = self.target_network(next_visual_states, next_text_instructions[0], next_spatial_infos)
            next_q_values = next_q_values.max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Compute loss
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Update target network
        if self.step_count % self.target_update == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.step_count += 1
        return loss.item()
    
    def train(self, 
              env: gym.Env,
              episodes: int = 1000,
              max_steps: int = 1000,
              save_path: str = "minecraft_clip_dqn.pth"):
        """Train the agent."""
        print(f"Starting training for {episodes} episodes...")
        
        for episode in range(episodes):
            visual_obs, text_obs, spatial_obs = env.reset()
            episode_reward = 0
            episode_length = 0
            
            for step in range(max_steps):
                # Preprocess observation
                visual_tensor, text, spatial_tensor = self.preprocess_observation(
                    visual_obs, text_obs, spatial_obs
                )
                
                # Get action
                action = self.q_network.get_action(
                    visual_tensor.unsqueeze(0), text, spatial_tensor.unsqueeze(0), self.epsilon
                )
                
                # Take action
                next_visual_obs, next_text_obs, next_spatial_obs, reward, done, truncated, info = env.step(action)
                
                # Store transition
                self.store_transition(
                    visual_obs, text_obs, spatial_obs, action, reward,
                    next_visual_obs, next_text_obs, next_spatial_obs, done
                )
                
                # Update observation
                visual_obs, text_obs, spatial_obs = next_visual_obs, next_text_obs, next_spatial_obs
                
                # Train step
                loss = self.train_step()
                
                episode_reward += reward
                episode_length += 1
                
                if done or truncated:
                    break
            
            # Update epsilon
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            
            # Store episode statistics
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            
            # Print progress
            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(self.episode_rewards[-100:])
                avg_length = np.mean(self.episode_lengths[-100:])
                print(f"Episode {episode + 1}/{episodes} - "
                      f"Avg Reward: {avg_reward:.2f} - "
                      f"Avg Length: {avg_length:.2f} - "
                      f"Epsilon: {self.epsilon:.3f}")
            
            # Save model periodically
            if (episode + 1) % 500 == 0:
                self.save_model(save_path)
        
        print("Training completed!")
        self.save_model(save_path)
    
    def save_model(self, path: str):
        """Save the trained model."""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'epsilon': self.epsilon,
            'step_count': self.step_count
        }, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load a trained model."""
        checkpoint = torch.load(path, map_location=device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.episode_rewards = checkpoint['episode_rewards']
        self.episode_lengths = checkpoint['episode_lengths']
        self.epsilon = checkpoint['epsilon']
        self.step_count = checkpoint['step_count']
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
    agent = MinecraftCLIPDQNAgent(
        state_dim=1024,
        action_dim=7,
        learning_rate=0.0001,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995
    )
    
    # Train agent
    agent.train(env, episodes=100, max_steps=100)
    
    print("Minecraft CLIP-DQN training completed!")
