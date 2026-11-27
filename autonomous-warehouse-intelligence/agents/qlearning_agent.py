"""
Tabular Q-Learning Agent with compact discrete state encoding for warehouse navigation.
"""

from collections import defaultdict
from pathlib import Path
from typing import Optional, Tuple, Union
import pickle
import numpy as np


class QLearningAgent:
    """
    Tabular Q-Learning Agent with state space compression designed
    for partial observability and local obstacle avoidance.
    """

    def __init__(
        self,
        alpha: float = 0.15,
        gamma: float = 0.98,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.996,
        seed: Optional[int] = None,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)

        # Q-table: maps state tuple -> np.ndarray of shape (5,)
        self.q_table: defaultdict = defaultdict(lambda: np.zeros(5, dtype=np.float32))

    @staticmethod
    def encode_state(obs: np.ndarray) -> Tuple:
        """
        Compact Discrete State Encoder:
        - Extracts normalized coordinates [rx, ry, tx, ty, has_pkg].
        - Local 7x7 patch is extracted from obs[5:].reshape(7, 7) centered at (3, 3).
        - Computes target direction signs:
            dr_sign = int(np.sign(round((tx - rx) * 100)))
            dc_sign = int(np.sign(round((ty - ry) * 100)))
        - Extracts immediate 4-neighbor blockage flags:
            up=(2,3), down=(4,3), left=(3,2), right=(3,4) (1 if in {1, 4} else 0).
        - Extracts 2-step lookahead blockage flags:
            (1,3), (5,3), (3,1), (3,5) (1 if in {1, 4} else 0).
        - Includes int(has_pkg).
        Returns hashable state tuple.
        """
        rx, ry, tx, ty, has_pkg = obs[:5]
        local_patch = obs[5:].reshape(7, 7)

        # Target direction relative signs (-1, 0, 1)
        dr_sign = int(np.sign(round(float(tx - rx) * 100)))
        dc_sign = int(np.sign(round(float(ty - ry) * 100)))

        # Immediate 1-step neighbors (up, down, left, right)
        up_1 = 1 if int(local_patch[2, 3]) in (1, 4) else 0
        down_1 = 1 if int(local_patch[4, 3]) in (1, 4) else 0
        left_1 = 1 if int(local_patch[3, 2]) in (1, 4) else 0
        right_1 = 1 if int(local_patch[3, 4]) in (1, 4) else 0

        # 2-step ahead lookahead flags
        up_2 = 1 if int(local_patch[1, 3]) in (1, 4) else 0
        down_2 = 1 if int(local_patch[5, 3]) in (1, 4) else 0
        left_2 = 1 if int(local_patch[3, 1]) in (1, 4) else 0
        right_2 = 1 if int(local_patch[3, 5]) in (1, 4) else 0

        pkg_flag = int(round(float(has_pkg)))

        return (
            dr_sign,
            dc_sign,
            up_1,
            down_1,
            left_1,
            right_1,
            up_2,
            down_2,
            left_2,
            right_2,
            pkg_flag,
        )

    def select_action(self, obs: np.ndarray, training: bool = True) -> int:
        """
        Epsilon-greedy action selection during training,
        pure greedy with random tie-breaking during evaluation.
        """
        state = self.encode_state(obs)
        q_values = self.q_table[state]

        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, 5))

        # Greedy choice with random tie-breaking among best actions
        max_q = np.max(q_values)
        best_actions = np.flatnonzero(q_values == max_q)
        return int(self.rng.choice(best_actions))

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
    ) -> None:
        """
        Bellman tabular update:
        Q(s,a) += alpha * (r + gamma * max_a' Q(s',a') * (1 - terminated) - Q(s,a))
        """
        state = self.encode_state(obs)
        next_state = self.encode_state(next_obs)

        current_q = self.q_table[state][action]
        next_max_q = np.max(self.q_table[next_state]) if not terminated else 0.0

        target = reward + self.gamma * next_max_q
        self.q_table[state][action] = current_q + self.alpha * (target - current_q)

    def decay_epsilon(self) -> None:
        """Multiplicative epsilon decay bounded below by epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath: Union[str, Path]) -> None:
        """Saves Q-table and agent parameters via pickle."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Convert defaultdict to standard dict for clean pickling
        payload = {
            "q_table": dict(self.q_table),
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load(self, filepath: Union[str, Path]) -> None:
        """Loads Q-table and parameters from pickle file."""
        with open(filepath, "rb") as f:
            payload = pickle.load(f)

        self.alpha = payload.get("alpha", self.alpha)
        self.gamma = payload.get("gamma", self.gamma)
        self.epsilon = payload.get("epsilon", self.epsilon)
        self.epsilon_min = payload.get("epsilon_min", self.epsilon_min)
        self.epsilon_decay = payload.get("epsilon_decay", self.epsilon_decay)

        self.q_table = defaultdict(lambda: np.zeros(5, dtype=np.float32))
        for state, q_vals in payload["q_table"].items():
            self.q_table[state] = np.array(q_vals, dtype=np.float32)
