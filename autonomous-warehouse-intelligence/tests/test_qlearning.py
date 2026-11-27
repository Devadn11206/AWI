"""
Unit tests for Tabular Q-Learning Agent.
"""

from pathlib import Path
import numpy as np
import pytest

from agents.qlearning_agent import QLearningAgent
from environment.warehouse import WarehouseEnv


class TestQLearningAgent:
    """Tests verifying state encoding, Bellman updates, serialization, and convergence."""

    def test_encode_state_deterministic_hashable(self):
        """1. encode_state produces deterministic, hashable tuples reflecting targets, obstacles, and pkg flags."""
        agent = QLearningAgent()

        # Build mock observation: 5 state features + 49 local patch
        # obs: [rx, ry, tx, ty, has_pkg, 49 window values]
        obs = np.zeros(54, dtype=np.float32)
        obs[0] = 0.2  # rx
        obs[1] = 0.2  # ry
        obs[2] = 0.5  # tx > rx -> dr_sign = +1
        obs[3] = 0.1  # ty < ry -> dc_sign = -1
        obs[4] = 0.0  # no pkg

        # Center of 7x7 patch is at (3, 3). In flattened obs[5:], index 5 + 3*7 + 3 = 29
        patch = obs[5:].reshape(7, 7)
        patch[2, 3] = 1.0  # Wall up
        patch[4, 3] = 0.0  # Open down
        patch[3, 2] = 4.0  # Dynamic left
        patch[3, 4] = 0.0  # Open right

        state1 = agent.encode_state(obs)
        assert isinstance(state1, tuple)
        # Hashable check
        test_dict = {state1: 1.0}
        assert test_dict[state1] == 1.0

        # Verify values: (dr_sign, dc_sign, up_1, down_1, left_1, right_1, up_2, down_2, left_2, right_2, pkg)
        assert state1[0] == 1   # dr_sign (+1)
        assert state1[1] == -1  # dc_sign (-1)
        assert state1[2] == 1   # up_1 (wall 1)
        assert state1[3] == 0   # down_1 (open)
        assert state1[4] == 1   # left_1 (dyn 4)
        assert state1[5] == 0   # right_1 (open)
        assert state1[10] == 0  # pkg_flag (0)

        # Alter package flag and verify state changes
        obs[4] = 1.0
        state2 = agent.encode_state(obs)
        assert state2[10] == 1
        assert state1 != state2

    def test_bellman_update_and_bootstrap_masking(self):
        """2. Bellman update() increases Q(s, a) on positive reward and respects terminated=True bootstrap masking."""
        agent = QLearningAgent(alpha=0.5, gamma=0.90)

        obs1 = np.zeros(54, dtype=np.float32)
        obs2 = np.ones(54, dtype=np.float32)

        state1 = agent.encode_state(obs1)
        state2 = agent.encode_state(obs2)

        # Pre-set Q(s2, :) to 10.0
        agent.q_table[state2][:] = 10.0

        # Case A: Non-terminal transition with reward +2.0
        # Target = r + gamma * max_a' Q(s', a') = 2.0 + 0.90 * 10.0 = 11.0
        # New Q = 0 + 0.5 * (11.0 - 0) = 5.5
        agent.update(obs1, action=1, reward=2.0, next_obs=obs2, terminated=False)
        assert agent.q_table[state1][1] == pytest.approx(5.5)

        # Case B: Terminal transition with reward +100.0 (bootstrap mask must zero next_max_q)
        # Target = r + gamma * 0 = 100.0
        # New Q = 0 + 0.5 * (100.0 - 0) = 50.0
        agent.update(obs1, action=2, reward=100.0, next_obs=obs2, terminated=True)
        assert agent.q_table[state1][2] == pytest.approx(50.0)

    def test_save_and_load(self, tmp_path: Path):
        """3. save() and load() preserve Q-table values and hyperparameters accurately."""
        agent = QLearningAgent(alpha=0.2, gamma=0.95, epsilon_start=0.5)

        obs = np.zeros(54, dtype=np.float32)
        state = agent.encode_state(obs)
        agent.q_table[state] = np.array([1.0, 2.5, -3.0, 4.0, 0.0], dtype=np.float32)

        save_file = tmp_path / "test_q_agent.pkl"
        agent.save(save_file)
        assert save_file.exists()

        new_agent = QLearningAgent()
        new_agent.load(save_file)

        assert new_agent.alpha == pytest.approx(0.2)
        assert new_agent.gamma == pytest.approx(0.95)
        assert new_agent.epsilon == pytest.approx(0.5)
        np.testing.assert_array_almost_equal(
            new_agent.q_table[state], np.array([1.0, 2.5, -3.0, 4.0, 0.0], dtype=np.float32)
        )

    def test_level1_training_quick_convergence(self):
        """4. Training on Level 1 for 400 episodes achieves >75% greedy evaluation success rate."""
        env = WarehouseEnv(level=1, max_steps=200)
        agent = QLearningAgent(
            alpha=0.15,
            gamma=0.98,
            epsilon_start=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.990,
            seed=42,
        )

        episodes = 400
        for ep in range(1, episodes + 1):
            obs, info = env.reset(seed=42 + ep * 100)
            done = False
            while not done:
                action = agent.select_action(obs, training=True)
                next_obs, reward, terminated, truncated, info = env.step(action)
                agent.update(obs, action, reward, next_obs, terminated)
                obs = next_obs
                done = terminated or truncated
            agent.decay_epsilon()

        # Greedy evaluation over 60 test episodes
        eval_episodes = 60
        successes = 0
        for ep in range(eval_episodes):
            obs, info = env.reset(seed=90000 + ep)
            done = False
            while not done:
                action = agent.select_action(obs, training=False)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            if terminated:
                successes += 1

        success_rate = (successes / eval_episodes) * 100.0
        assert success_rate >= 75.0, f"Expected >= 75% success, got {success_rate:.1f}%"
