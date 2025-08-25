"""
CLIP-Enhanced Deep Q-Network (DQN) Implementation

This module implements a DQN agent that uses CLIP (Contrastive Language-Image Pre-Training)
for multimodal state representation in environments with both visual and textual inputs.

Author: Dinesh Saggurthi
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Resize, ToTensor
from collections import namedtuple, deque
from PIL import Image
import random
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict, Any

try:
    from clip import clip
except ImportError:
    print("CLIP not installed. Install with: pip install git+https://github.com/openai/CLIP.git")
    raise

# Named tuple for storing transitions in replay buffer
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'done'))


class CustomCNN(nn.Module):
    """
    Custom CNN for image feature extraction.
    Alternative to CLIP's vision encoder for lightweight processing.
    """
    
    def __init__(self, input_channels: int = 3, output_dim: int = 512):
        super(CustomCNN, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.fc = nn.Linear(64 * 8 * 8, output_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc(x)
        return x


class DQN(nn.Module):
    """
    Deep Q-Network with customizable architecture.
    """
    
    def __init__(self, input_size: int, output_size: int, hidden_sizes: list = None):
        super(DQN, self).__init__()
        
        if hidden_sizes is None:
            hidden_sizes = [128, 64]
            
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU()
            ])
            prev_size = hidden_size
            
        layers.append(nn.Linear(prev_size, output_size))
        
        self.model = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)  # Flatten
        return self.model(x)


class ReplayBuffer:
    """
    Experience replay buffer for storing and sampling transitions.
    """
    
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.memory = deque(maxlen=capacity)
        
    def push(self, state: torch.Tensor, action: int, next_state: torch.Tensor, 
             reward: float, done: bool) -> None:
        """Store a transition in the buffer."""
        self.memory.append(Transition(state, action, next_state, reward, done))
        
    def sample(self, batch_size: int) -> list:
        """Sample a batch of transitions."""
        return random.sample(self.memory, batch_size)
    
    def __len__(self) -> int:
        return len(self.memory)


class CLIPDQNAgent:
    """
    DQN Agent enhanced with CLIP for multimodal environments.
    
    This agent processes both visual and textual information using CLIP embeddings
    and learns optimal policies through Deep Q-Learning.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 0.001,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        min_epsilon: float = 0.1,
        batch_size: int = 32,
        memory_size: int = 10000,
        target_update_interval: int = 10,
        device: Optional[str] = None,
        use_custom_cnn: bool = True
    ):
        """
        Initialize CLIP-DQN Agent.
        
        Args:
            state_dim: Dimension of the state space
            action_dim: Number of possible actions
            lr: Learning rate
            gamma: Discount factor
            epsilon: Initial exploration rate
            epsilon_decay: Exploration decay rate
            min_epsilon: Minimum exploration rate
            batch_size: Batch size for training
            memory_size: Size of replay buffer
            target_update_interval: Frequency of target network updates
            device: Device to run on ('cuda' or 'cpu')
            use_custom_cnn: Whether to use custom CNN instead of CLIP for images
        """
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        self.use_custom_cnn = use_custom_cnn
        
        # Device setup
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Initialize CLIP model
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/16", device=self.device)
        self.clip_model.eval()  # Set to evaluation mode
        
        # Initialize custom CNN if specified
        if self.use_custom_cnn:
            self.custom_cnn = CustomCNN().to(self.device)
        
        # Initialize DQN networks
        self.dqn = DQN(state_dim, action_dim).to(self.device)
        self.target_dqn = DQN(state_dim, action_dim).to(self.device)
        self.target_dqn.load_state_dict(self.dqn.state_dict())
        
        # Initialize optimizer and loss function
        self.optimizer = optim.Adam(self.dqn.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        
        # Initialize replay buffer
        self.memory = ReplayBuffer(memory_size)
        
        # Image preprocessing
        self.transform = Compose([Resize((32, 32)), ToTensor()])
        
        # Training statistics
        self.training_stats = {
            'episode_rewards': [],
            'losses': [],
            'epsilon_values': []
        }
        
    def preprocess_observation(self, observation: Dict[str, Any]) -> torch.Tensor:
        """
        Preprocess multimodal observation using CLIP.
        
        Args:
            observation: Dictionary containing 'image', 'mission', and 'direction'
            
        Returns:
            Concatenated feature tensor
        """
        # Process image
        image = Image.fromarray(observation['image'])
        
        if self.use_custom_cnn:
            # Use custom CNN
            image_transformed = self.transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                image_features = self.custom_cnn(image_transformed)
        else:
            # Use CLIP vision encoder
            image_preprocessed = self.clip_preprocess(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                image_features = self.clip_model.encode_image(image_preprocessed)
        
        # Process text (mission)
        mission_tokens = clip.tokenize([observation['mission']]).to(self.device)
        with torch.no_grad():
            text_features = self.clip_model.encode_text(mission_tokens)
        
        # Process direction
        direction = torch.tensor([observation['direction']], dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # Concatenate all features
        state = torch.cat((image_features, direction, text_features), dim=1)
        
        return state
    
    def select_action(self, state: torch.Tensor) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state tensor
            
        Returns:
            Selected action
        """
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        else:
            with torch.no_grad():
                q_values = self.dqn(state)
                return q_values.argmax().item()
    
    def update_epsilon(self) -> None:
        """Update exploration rate."""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        self.training_stats['epsilon_values'].append(self.epsilon)
    
    def train_step(self) -> Optional[float]:
        """
        Perform one training step.
        
        Returns:
            Loss value if training occurred, None otherwise
        """
        if len(self.memory) < self.batch_size:
            return None
        
        # Sample batch from replay buffer
        transitions = self.memory.sample(self.batch_size)
        batch = Transition(*zip(*transitions))
        
        # Convert to tensors
        state_batch = torch.cat(batch.state).to(self.device)
        action_batch = torch.tensor(batch.action, dtype=torch.long).to(self.device)
        next_state_batch = torch.cat(batch.next_state).to(self.device)
        reward_batch = torch.tensor(batch.reward, dtype=torch.float).to(self.device)
        done_batch = torch.tensor(batch.done, dtype=torch.float).to(self.device)
        
        # Compute current Q values
        current_q_values = self.dqn(state_batch).gather(1, action_batch.unsqueeze(1)).squeeze(1)
        
        # Compute next Q values using target network
        with torch.no_grad():
            next_q_values = self.target_dqn(next_state_batch).max(1)[0]
            target_q_values = reward_batch + (self.gamma * next_q_values * (1 - done_batch))
        
        # Compute loss
        loss = self.criterion(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self) -> None:
        """Update target network with current network weights."""
        self.target_dqn.load_state_dict(self.dqn.state_dict())
    
    def train(self, env, num_episodes: int = 1000, save_interval: int = 100) -> None:
        """
        Train the agent.
        
        Args:
            env: Environment to train on
            num_episodes: Number of episodes to train
            save_interval: Frequency of model saving
        """
        print(f"Starting training for {num_episodes} episodes...")
        
        for episode in range(num_episodes):
            observation, _ = env.reset()
            state = self.preprocess_observation(observation)
            total_reward = 0
            done = False
            episode_losses = []
            
            while not done:
                # Select and execute action
                action = self.select_action(state)
                next_observation, reward, done, truncated, info = env.step(action)
                done = done or truncated
                
                # Process next state
                next_state = self.preprocess_observation(next_observation)
                
                # Store transition
                self.memory.push(state, action, next_state, reward, done)
                
                # Train
                loss = self.train_step()
                if loss is not None:
                    episode_losses.append(loss)
                
                state = next_state
                total_reward += reward
            
            # Update target network
            if episode % self.target_update_interval == 0:
                self.update_target_network()
            
            # Update exploration rate
            self.update_epsilon()
            
            # Store statistics
            self.training_stats['episode_rewards'].append(total_reward)
            if episode_losses:
                self.training_stats['losses'].append(np.mean(episode_losses))
            
            # Print progress
            if episode % 100 == 0:
                avg_reward = np.mean(self.training_stats['episode_rewards'][-100:])
                print(f"Episode {episode}, Avg Reward: {avg_reward:.2f}, Epsilon: {self.epsilon:.3f}")
            
            # Save model
            if episode % save_interval == 0 and episode > 0:
                self.save_model(f"saved_models/clip_dqn_episode_{episode}.pth")
        
        print("Training completed!")
    
    def evaluate(self, env, num_episodes: int = 100) -> float:
        """
        Evaluate the trained agent.
        
        Args:
            env: Environment to evaluate on
            num_episodes: Number of episodes to evaluate
            
        Returns:
            Average reward over evaluation episodes
        """
        total_rewards = []
        old_epsilon = self.epsilon
        self.epsilon = 0  # No exploration during evaluation
        
        for episode in range(num_episodes):
            observation, _ = env.reset()
            state = self.preprocess_observation(observation)
            total_reward = 0
            done = False
            
            while not done:
                action = self.select_action(state)
                next_observation, reward, done, truncated, info = env.step(action)
                done = done or truncated
                
                state = self.preprocess_observation(next_observation)
                total_reward += reward
            
            total_rewards.append(total_reward)
        
        self.epsilon = old_epsilon  # Restore original epsilon
        avg_reward = np.mean(total_rewards)
        print(f"Evaluation over {num_episodes} episodes: Average Reward = {avg_reward:.2f}")
        
        return avg_reward
    
    def save_model(self, filepath: str) -> None:
        """Save the trained model."""
        torch.save({
            'dqn_state_dict': self.dqn.state_dict(),
            'target_dqn_state_dict': self.target_dqn.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_stats': self.training_stats,
            'hyperparameters': {
                'lr': self.lr,
                'gamma': self.gamma,
                'epsilon': self.epsilon,
                'batch_size': self.batch_size
            }
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load a trained model."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.dqn.load_state_dict(checkpoint['dqn_state_dict'])
        self.target_dqn.load_state_dict(checkpoint['target_dqn_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_stats = checkpoint['training_stats']
        print(f"Model loaded from {filepath}")
    
    def plot_training_stats(self) -> None:
        """Plot training statistics."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Episode rewards
        axes[0, 0].plot(self.training_stats['episode_rewards'])
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        
        # Moving average of rewards
        if len(self.training_stats['episode_rewards']) > 100:
            moving_avg = np.convolve(self.training_stats['episode_rewards'], 
                                   np.ones(100)/100, mode='valid')
            axes[0, 1].plot(moving_avg)
            axes[0, 1].set_title('Moving Average Reward (100 episodes)')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Reward')
        
        # Losses
        if self.training_stats['losses']:
            axes[1, 0].plot(self.training_stats['losses'])
            axes[1, 0].set_title('Training Loss')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Loss')
        
        # Epsilon values
        axes[1, 1].plot(self.training_stats['epsilon_values'])
        axes[1, 1].set_title('Epsilon (Exploration Rate)')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Epsilon')
        
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # Example usage
    import gymnasium as gym
    
    # Create environment
    env = gym.make("BabyAI-GoToRedBallGrey-v0", render_mode="rgb_array")
    
    # Initialize agent
    agent = CLIPDQNAgent(
        state_dim=1025,  # 512 (image) + 1 (direction) + 512 (text)
        action_dim=env.action_space.n,
        lr=0.001,
        gamma=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        min_epsilon=0.1
    )
    
    # Train agent
    agent.train(env, num_episodes=1000)
    
    # Evaluate agent
    agent.evaluate(env, num_episodes=100)
    
    # Plot results
    agent.plot_training_stats()
