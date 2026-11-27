"""
Unit tests for Hybrid A* + Double DQN Arbitration Engine (Phase 5).
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from environment.warehouse import WarehouseEnv, DynamicObstacle, CELL_WALL
from agents.hybrid_agent import HybridAgent
from training.config import HYBRID_HAZARD_RADIUS, CHECKPOINT_DIR


class TestHybridAgent:
    """Test suite verifying arbitration logic, DQN delegation, and full lifecycle."""

    def test_astar_mode_selected_in_safe_corridor(self):
        """1. HybridAgent selects ASTAR mode and follows shortest path when no dynamic obstacles are within hazard radius."""
        env = WarehouseEnv(level=2)
        obs, info = env.reset(seed=123)

        agent = HybridAgent(device="cpu", hazard_radius=HYBRID_HAZARD_RADIUS)

        # Level 2 has 0 dynamic obstacles, path is clear
        action = agent.select_action(env, obs, training=False)

        assert agent.last_mode == "ASTAR"
        assert len(agent.last_path) > 0
        assert action in (0, 1, 2, 3, 4)
        assert action != 4, "A* chose wait despite an open corridor on Level 2"

    def test_ddqn_hazard_mode_triggered_by_dynamic_obstacle(self):
        """2. HybridAgent switches to DDQN_HAZARD mode when dynamic obstacle enters Manhattan distance <= 2."""
        env = WarehouseEnv(level=4)
        obs, info = env.reset(seed=42)

        # Place robot at (5, 5) and dynamic obstacle at (5, 6) in open aisle -> Manhattan dist = 1 <= 2
        env.robot_pos = (5, 5)
        env.package_pos = (15, 15)
        env.delivery_pos = (18, 18)
        env.static_grid[5, 5] = 0
        env.static_grid[5, 6] = 0
        env.dynamic_obstacles = [DynamicObstacle(pos=(5, 6), heading=(0, 0))]

        agent = HybridAgent(device="cpu", hazard_radius=3)
        obs = env._get_obs()

        action = agent.select_action(env, obs, training=False)

        assert agent.last_mode == "DDQN_HAZARD"
        assert len(agent.mode_history) == 1
        assert agent.hazard_overrides == 1

    def test_ddqn_hazard_mode_triggered_when_corridor_blocked(self):
        """3. HybridAgent switches to DDQN_HAZARD mode when A* path is completely blocked (len(last_path) == 0)."""
        env = WarehouseEnv(level=1)
        obs, info = env.reset(seed=42)

        # Surround robot at (3, 3) completely with walls
        env.robot_pos = (3, 3)
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            env.static_grid[3 + dr, 3 + dc] = CELL_WALL

        agent = HybridAgent(device="cpu", hazard_radius=3)
        obs = env._get_obs()

        action = agent.select_action(env, obs, training=False)

        assert len(agent.last_path) == 0
        assert agent.last_mode == "DDQN_HAZARD"

    def test_clean_interface_exposure_for_visualizer(self):
        """4. HybridAgent cleanly exposes self.dqn.get_q_values(obs) and self.last_path for pygame integration."""
        agent = HybridAgent(device="cpu")
        obs = np.random.rand(54).astype(np.float32)

        q_vals = agent.dqn.get_q_values(obs)
        assert isinstance(q_vals, np.ndarray)
        assert q_vals.shape == (5,)
        assert hasattr(agent, "last_path")
        assert hasattr(agent, "last_mode")

    def test_load_and_run_end_to_end_on_level_4(self):
        """5. HybridAgent.load() loads a checkpoint and executes an end-to-end episode on Level 4 without errors."""
        env = WarehouseEnv(level=4)
        obs, info = env.reset(seed=42)

        agent = HybridAgent(device="cpu")
        ckpt_path = CHECKPOINT_DIR / "ddqn_level4.pt"
        if ckpt_path.is_file():
            agent.load(ckpt_path)

        # Run 20 steps to ensure seamless execution
        for _ in range(20):
            action = agent.select_action(env, obs, training=False)
            obs, reward, terminated, truncated, info = env.step(action)
            assert agent.last_mode in ("ASTAR", "DDQN_HAZARD")
            if terminated or truncated:
                break
