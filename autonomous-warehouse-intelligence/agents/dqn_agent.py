"""
Double Deep Q-Network (Double DQN) with Replay Buffer and LayerNorm.
Designed for autonomous warehouse navigation with GPU acceleration.
"""

from collections import deque
from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    """
    Q-Network for 54-dimensional warehouse observation vector:
    5 normalized state features + 49 flattened local sensor patch.
    Grid values 0..4 in the local patch are scaled into [0, 1].
    """

    def __init__(self, state_dim: int = 54, action_dim: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Scale grid cell values (index 5 to 53) from [0, 4] to [0, 1] if needed
        # x is assumed to be shape (batch_size, 54)
        if x.shape[-1] == 54:
            state_feats = x[:, :5]
            patch_feats = x[:, 5:] / 4.0
            x = torch.cat([state_feats, patch_feats], dim=-1)
        return self.net(x)


class ReplayBuffer:
    """
    Circular replay buffer storing (state, action, reward, next_state, done).
    Samples random mini-batches as PyTorch tensors on the target device.
    """

    def __init__(self, capacity: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append(
            (
                np.array(state, dtype=np.float32),
                int(action),
                float(reward),
                np.array(next_state, dtype=np.float32),
                float(done),
            )
        )

    def sample(
        self, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*[self.buffer[idx] for idx in indices])

        states_t = torch.as_tensor(np.array(states), dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(np.array(actions), dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(np.array(rewards), dtype=torch.float32, device=self.device)
        next_states_t = torch.as_tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(np.array(dones), dtype=torch.float32, device=self.device)

        return states_t, actions_t, rewards_t, next_states_t, dones_t

    def __len__(self) -> int:
        return len(self.buffer)


class DDQNAgent:
    """
    Double DQN Agent with target decoupling, gradient clipping,
    and automatic GPU (CUDA) acceleration.
    """

    def __init__(
        self,
        state_dim: int = 54,
        action_dim: int = 5,
        lr: float = 1e-3,
        gamma: float = 0.99,
        batch_size: int = 64,
        buffer_capacity: int = 50_000,
        min_replay_size: int = 1_000,
        target_sync_freq: int = 500,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.997,
        grad_clip: float = 1.0,
        seed: Optional[int] = None,
        device: Optional[str] = None,
    ):
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.min_replay_size = min_replay_size
        self.target_sync_freq = target_sync_freq
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.grad_clip = grad_clip

        self.online_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.criterion = nn.SmoothL1Loss()  # Huber loss

        self.memory = ReplayBuffer(buffer_capacity, self.device)
        self.total_train_steps = 0

    def select_action(self, obs: np.ndarray, training: bool = True) -> int:
        """Epsilon-greedy during training; greedy argmax during evaluation."""
        if training and np.random.rand() < self.epsilon:
            return int(np.random.randint(0, self.action_dim))

        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.online_net(obs_t)
            return int(q_values.argmax(dim=1).item())

    def get_q_values(self, obs: np.ndarray) -> np.ndarray:
        """Returns raw 5-action Q-values for saliency / visualizer overlays."""
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.online_net(obs_t)
            return q_values.cpu().squeeze(0).numpy()

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.memory.push(state, action, reward, next_state, done)

    def train_step(self) -> Optional[float]:
        """
        Executes a Double DQN gradient step:
        Online net picks best action, target net evaluates that action.
        """
        if len(self.memory) < self.min_replay_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        # Current predicted Q(s, a)
        current_q = self.online_net(states).gather(1, actions).squeeze(1)

        # Double DQN target computation:
        with torch.no_grad():
            # Online network selects the greedy action for next state
            next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
            # Target network evaluates the Q-value of that selected action
            next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            targets = rewards + self.gamma * next_q * (1.0 - dones)

        loss = self.criterion(current_q, targets)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip)
        self.optimizer.step()

        self.total_train_steps += 1
        if self.total_train_steps % self.target_sync_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return float(loss.item())

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath: Union[str, Path]) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "online_net": self.online_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "total_train_steps": self.total_train_steps,
            },
            path,
        )

    def load(self, filepath: Union[str, Path]) -> None:
        checkpoint = torch.load(filepath, map_location=self.device)
        self.online_net.load_state_dict(checkpoint["online_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon)
        self.total_train_steps = checkpoint.get("total_train_steps", self.total_train_steps)
