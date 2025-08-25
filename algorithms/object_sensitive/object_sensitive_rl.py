"""
Object-Sensitive Reinforcement Learning Implementation

This module implements state-of-the-art Object-Sensitive Reinforcement Learning algorithms
based on recent research papers. It includes object detection, attention mechanisms,
and object-aware policies for environments where objects play a crucial role.

Key Papers Implemented:
1. "Object-Oriented Deep Reinforcement Learning" - Object detection and attention
2. "Object-Centric Representations for Reinforcement Learning" - Object-centric policies
3. "Attention-Based Object Detection in RL" - Multi-head attention for objects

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
import cv2
from PIL import Image
import random
from collections import deque
import json
import os
from torch.distributions import Categorical, Normal
from torchvision.models import detection
from torchvision.transforms import functional as TF

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ObjectDetector(nn.Module):
    """
    Object detection module using pre-trained Faster R-CNN.
    Extracts object proposals and features from visual observations.
    """
    
    def __init__(self, num_classes: int = 91, pretrained: bool = True):
        super(ObjectDetector, self).__init__()
        
        # Load pre-trained Faster R-CNN
        self.detector = detection.fasterrcnn_resnet50_fpn(
            pretrained=pretrained,
            num_classes=num_classes
        )
        
        # Freeze backbone for feature extraction
        for param in self.detector.backbone.parameters():
            param.requires_grad = False
        
        # Object feature dimension
        self.object_feature_dim = 1024
        
    def forward(self, images: torch.Tensor) -> Tuple[List[torch.Tensor], List[Dict]]:
        """
        Forward pass for object detection.
        
        Args:
            images: Batch of images (batch_size, channels, height, width)
            
        Returns:
            object_features: List of object feature tensors
            detections: List of detection dictionaries
        """
        # Run object detection
        detections = self.detector(images)
        
        # Extract object features from the last layer
        object_features = []
        for i, detection in enumerate(detections):
            if len(detection['boxes']) > 0:
                # Get features for detected objects
                features = self.detector.roi_heads.box_head(
                    self.detector.roi_heads.box_roi_pool(
                        [self.detector.backbone(images[i:i+1])],
                        [detection['boxes']],
                        [images[i:i+1].shape[-2:]]
                    )
                )
                object_features.append(features)
            else:
                # No objects detected, use zero features
                object_features.append(torch.zeros(1, self.object_feature_dim, device=device))
        
        return object_features, detections

class ObjectAttention(nn.Module):
    """
    Multi-head attention mechanism for object-aware reasoning.
    Implements attention over detected objects and their relationships.
    """
    
    def __init__(self, 
                 object_feature_dim: int = 1024,
                 hidden_dim: int = 512,
                 num_heads: int = 8,
                 num_layers: int = 2):
        super(ObjectAttention, self).__init__()
        
        self.object_feature_dim = object_feature_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        # Object feature projection
        self.object_projection = nn.Linear(object_feature_dim, hidden_dim)
        
        # Multi-head attention layers
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
            for _ in range(num_layers)
        ])
        
        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        # Final output projection
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, object_features: List[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through object attention mechanism.
        
        Args:
            object_features: List of object feature tensors from different images
            
        Returns:
            Attended object representation
        """
        # Pad sequences to same length
        max_objects = max(feat.size(0) for feat in object_features)
        batch_size = len(object_features)
        
        # Create padded tensor
        padded_features = torch.zeros(batch_size, max_objects, self.object_feature_dim, device=device)
        attention_mask = torch.zeros(batch_size, max_objects, dtype=torch.bool, device=device)
        
        for i, feat in enumerate(object_features):
            num_objects = feat.size(0)
            padded_features[i, :num_objects] = feat
            attention_mask[i, num_objects:] = True
        
        # Project to hidden dimension
        projected_features = self.object_projection(padded_features)
        
        # Apply attention layers
        attended_features = projected_features
        for layer_idx in range(self.num_layers):
            # Self-attention
            attended_features, _ = self.attention_layers[layer_idx](
                attended_features, attended_features, attended_features,
                key_padding_mask=attention_mask
            )
            
            # Residual connection and layer norm
            attended_features = self.layer_norms[layer_idx](
                attended_features + projected_features
            )
            
            # Feed-forward network
            ffn_output = self.ffn(attended_features)
            attended_features = self.layer_norms[layer_idx](
                ffn_output + attended_features
            )
        
        # Global pooling over objects
        # Mask out padding objects
        masked_features = attended_features.masked_fill(attention_mask.unsqueeze(-1), 0)
        object_counts = (~attention_mask).sum(dim=1, keepdim=True).float()
        
        # Average pooling over valid objects
        pooled_features = masked_features.sum(dim=1) / (object_counts + 1e-8)
        
        # Final projection
        output = self.output_projection(pooled_features)
        
        return output

class ObjectAwarePolicy(nn.Module):
    """
    Object-aware policy network that considers object relationships.
    Combines visual features with object-aware representations.
    """
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 object_feature_dim: int = 1024,
                 hidden_dim: int = 512,
                 use_objects: bool = True):
        super(ObjectAwarePolicy, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.use_objects = use_objects
        
        # Visual feature processing
        self.visual_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
        if use_objects:
            # Object-aware components
            self.object_attention = ObjectAttention(
                object_feature_dim=object_feature_dim,
                hidden_dim=hidden_dim // 2
            )
            
            # Feature fusion
            self.feature_fusion = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, hidden_dim // 2)
            )
        
        # Policy head
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, action_dim)
        )
        
    def forward(self, 
                visual_state: torch.Tensor,
                object_features: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        """
        Forward pass through the policy network.
        
        Args:
            visual_state: Visual observation features
            object_features: Optional list of object feature tensors
            
        Returns:
            Action logits
        """
        # Process visual features
        visual_features = self.visual_encoder(visual_state)
        
        if self.use_objects and object_features is not None:
            # Process object features through attention
            object_aware_features = self.object_attention(object_features)
            
            # Fuse visual and object features
            combined_features = torch.cat([visual_features, object_aware_features], dim=-1)
            fused_features = self.feature_fusion(combined_features)
        else:
            fused_features = visual_features
        
        # Policy output
        action_logits = self.policy_head(fused_features)
        
        return action_logits

class ObjectAwareValue(nn.Module):
    """
    Object-aware value network for critic function.
    Estimates state values considering object relationships.
    """
    
    def __init__(self,
                 state_dim: int,
                 object_feature_dim: int = 1024,
                 hidden_dim: int = 512,
                 use_objects: bool = True):
        super(ObjectAwareValue, self).__init__()
        
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.use_objects = use_objects
        
        # Visual feature processing
        self.visual_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
        if use_objects:
            # Object-aware components
            self.object_attention = ObjectAttention(
                object_feature_dim=object_feature_dim,
                hidden_dim=hidden_dim // 2
            )
            
            # Feature fusion
            self.feature_fusion = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, hidden_dim // 2)
            )
        
        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1)
        )
        
    def forward(self, 
                visual_state: torch.Tensor,
                object_features: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        """
        Forward pass through the value network.
        
        Args:
            visual_state: Visual observation features
            object_features: Optional list of object feature tensors
            
        Returns:
            State value
        """
        # Process visual features
        visual_features = self.visual_encoder(visual_state)
        
        if self.use_objects and object_features is not None:
            # Process object features through attention
            object_aware_features = self.object_attention(object_features)
            
            # Fuse visual and object features
            combined_features = torch.cat([visual_features, object_aware_features], dim=-1)
            fused_features = self.feature_fusion(combined_features)
        else:
            fused_features = visual_features
        
        # Value output
        value = self.value_head(fused_features)
        
        return value

class ObjectSensitivePPOAgent:
    """
    Object-Sensitive PPO agent that leverages object detection and attention.
    Implements the core PPO algorithm with object-aware components.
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
                 batch_size: int = 64,
                 use_objects: bool = True):
        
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
        self.use_objects = use_objects
        
        # Object detection module
        if use_objects:
            self.object_detector = ObjectDetector().to(device)
        
        # Networks
        self.policy_network = ObjectAwarePolicy(
            state_dim, action_dim, use_objects=use_objects
        ).to(device)
        
        self.value_network = ObjectAwareValue(
            state_dim, use_objects=use_objects
        ).to(device)
        
        # Optimizers
        self.policy_optimizer = optim.Adam(self.policy_network.parameters(), lr=learning_rate)
        self.value_optimizer = optim.Adam(self.value_network.parameters(), lr=learning_rate)
        
        # Training variables
        self.episode_rewards = []
        self.episode_lengths = []
        
    def preprocess_observation(self, 
                              visual_obs: np.ndarray) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        Preprocess observation and detect objects.
        
        Args:
            visual_obs: Raw visual observation
            
        Returns:
            Processed visual features and object features
        """
        # Convert to tensor
        visual_tensor = torch.FloatTensor(visual_obs).to(device)
        
        if self.use_objects:
            # Detect objects
            with torch.no_grad():
                object_features, detections = self.object_detector(visual_tensor.unsqueeze(0))
            
            # Extract visual features (flatten)
            visual_features = visual_tensor.view(visual_tensor.size(0), -1)
            
            return visual_features, object_features
        else:
            # No object detection
            visual_features = visual_tensor.view(visual_tensor.size(0), -1)
            return visual_features, None
    
    def get_action(self, 
                   visual_state: torch.Tensor,
                   object_features: Optional[List[torch.Tensor]] = None) -> Tuple[int, torch.Tensor]:
        """Get action and log probability."""
        action_logits = self.policy_network(visual_state, object_features)
        action_probs = F.softmax(action_logits, dim=-1)
        action_dist = Categorical(action_probs)
        action = action_dist.sample()
        log_prob = action_dist.log_prob(action)
        
        return action.item(), log_prob
    
    def get_value(self, 
                  visual_state: torch.Tensor,
                  object_features: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        """Get state value estimate."""
        return self.value_network(visual_state, object_features)
    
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
                   object_features_list: List[Optional[List[torch.Tensor]]],
                   actions: torch.Tensor,
                   old_log_probs: torch.Tensor,
                   advantages: torch.Tensor,
                   returns: torch.Tensor) -> Dict[str, float]:
        """Perform one PPO training step."""
        
        # Policy loss
        action_logits = self.policy_network(visual_states, object_features_list[0])
        action_probs = F.softmax(action_logits, dim=-1)
        action_dist = Categorical(action_probs)
        log_probs = action_dist.log_prob(actions)
        
        ratio = torch.exp(log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # Value loss
        values = self.value_network(visual_states, object_features_list[0]).squeeze()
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
              save_path: str = "object_sensitive_ppo.pth"):
        """Train the agent using PPO."""
        print(f"Starting Object-Sensitive PPO training for {episodes} episodes...")
        
        for episode in range(episodes):
            # Collect episode data
            episode_data = {
                'visual_states': [],
                'object_features': [],
                'actions': [],
                'rewards': [],
                'log_probs': [],
                'values': [],
                'dones': []
            }
            
            obs = env.reset()
            episode_reward = 0
            episode_length = 0
            
            for step in range(max_steps):
                # Preprocess observation
                visual_features, object_features = self.preprocess_observation(obs)
                
                # Get action and log probability
                action, log_prob = self.get_action(visual_features, object_features)
                
                # Get value estimate
                with torch.no_grad():
                    value = self.get_value(visual_features, object_features).item()
                
                # Take action
                next_obs, reward, done, truncated, info = env.step(action)
                
                # Store transition
                episode_data['visual_states'].append(visual_features)
                episode_data['object_features'].append(object_features)
                episode_data['actions'].append(action)
                episode_data['rewards'].append(reward)
                episode_data['log_probs'].append(log_prob.item())
                episode_data['values'].append(value)
                episode_data['dones'].append(done)
                
                # Update observation
                obs = next_obs
                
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
            object_features_list = episode_data['object_features']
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
                    batch_object_features = [object_features_list[i] for i in batch_indices]
                    batch_actions = actions[batch_indices]
                    batch_old_log_probs = old_log_probs[batch_indices]
                    batch_advantages = advantages[batch_indices]
                    batch_returns = returns[batch_indices]
                    
                    # Training step
                    loss_info = self.train_step(
                        batch_visual_states,
                        batch_object_features,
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
        
        print("Object-Sensitive PPO training completed!")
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

def create_object_sensitive_env(env_name: str = "CartPole-v1"):
    """
    Create an environment suitable for object-sensitive RL.
    This is a placeholder for actual environment integration.
    """
    # For now, we'll use a standard gym environment
    # In practice, you would use environments with rich visual observations
    
    class MockObjectSensitiveEnv:
        def __init__(self):
            self.action_space = gym.spaces.Discrete(2)
            self.observation_space = gym.spaces.Box(
                low=0, high=255, shape=(64, 64, 3), dtype=np.uint8
            )
            self.step_count = 0
            
        def reset(self):
            self.step_count = 0
            obs = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
            return obs
            
        def step(self, action):
            self.step_count += 1
            reward = np.random.uniform(-1, 1)
            done = self.step_count >= 100
            truncated = False
            
            next_obs = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
            
            return next_obs, reward, done, truncated, {}
    
    return MockObjectSensitiveEnv()

if __name__ == "__main__":
    # Example usage
    env = create_object_sensitive_env()
    
    # Create agent
    agent = ObjectSensitivePPOAgent(
        state_dim=64*64*3,  # Flattened image dimensions
        action_dim=2,
        learning_rate=0.0003,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        use_objects=True
    )
    
    # Train agent
    agent.train(env, episodes=100, max_steps=100)
    
    print("Object-Sensitive PPO training completed!")
