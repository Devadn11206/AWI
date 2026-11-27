"""
Unit tests for WarehouseEnv in Autonomous Warehouse Intelligence (AWI).
"""

import numpy as np
import pytest
from environment.warehouse import (
    WarehouseEnv,
    CELL_EMPTY,
    CELL_WALL,
    CELL_PACKAGE,
    CELL_DELIVERY,
    CELL_DYNAMIC,
    DynamicObstacle,
)


class TestWarehouseEnv:
    """Test suite for Gymnasium warehouse environment specifications."""

    @pytest.mark.parametrize("lvl", [1, 2, 3, 4, 5])
    def test_observation_space_and_bounds(self, lvl: int):
        """1. Observation shape ((54,)), dtype (float32), and value bounds across all 5 levels."""
        env = WarehouseEnv(level=lvl)
        obs, info = env.reset(seed=100 + lvl)

        assert obs.shape == (54,), f"Level {lvl} obs shape is {obs.shape}, expected (54,)"
        assert obs.dtype == np.float32, f"Level {lvl} obs dtype is {obs.dtype}, expected float32"
        assert env.observation_space.contains(obs), f"Level {lvl} observation not contained in observation_space"

        # Check state features normalized: robot row/col, target row/col in [0, 1], has_package in {0, 1}
        state_features = obs[:5]
        assert np.all(state_features[:4] >= 0.0) and np.all(state_features[:4] <= 1.0)
        assert state_features[4] in (0.0, 1.0)

        # Check local window values in [0, 4]
        window_features = obs[5:]
        assert len(window_features) == 49
        assert np.all(window_features >= 0.0) and np.all(window_features <= 4.0)

        # Step and check observation properties persist
        next_obs, reward, term, trunc, info = env.step(4)  # Wait
        assert next_obs.shape == (54,)
        assert next_obs.dtype == np.float32
        assert env.observation_space.contains(next_obs)

    def test_deterministic_seed_reproducibility(self):
        """2. Deterministic seed reproducibility (reset(seed=42) produces identical layouts and spawns)."""
        env1 = WarehouseEnv(level=4)
        obs1, info1 = env1.reset(seed=42)

        env2 = WarehouseEnv(level=4)
        obs2, info2 = env2.reset(seed=42)

        np.testing.assert_array_equal(obs1, obs2)
        assert info1["robot_pos"] == info2["robot_pos"]
        assert info1["package_pos"] == info2["package_pos"]
        assert info1["delivery_pos"] == info2["delivery_pos"]
        assert info1["dynamic_obstacles"] == info2["dynamic_obstacles"]
        np.testing.assert_array_equal(env1.get_full_grid(), env2.get_full_grid())

    def test_collision_handling(self):
        """3. Wall and dynamic obstacle collision handling (-10 penalty, position unchanged, collisions counter incremented)."""
        env = WarehouseEnv(level=1)
        env.reset(seed=42)

        # Force robot to top-left corner (0, 0)
        env.robot_pos = (0, 0)
        initial_collisions = env.collisions

        # Attempt to move Up (-1, 0) -> Out of bounds wall collision
        obs, reward, terminated, truncated, info = env.step(0)  # Up
        assert env.robot_pos == (0, 0), "Robot position changed despite wall collision"
        assert env.collisions == initial_collisions + 1, "Collision count not incremented"
        # Base penalty (-1.0) + collision penalty (-10.0) = -11.0 (no distance change)
        assert reward == pytest.approx(-11.0)

        # Test collision against dynamic obstacle
        env_dyn = WarehouseEnv(level=4)
        env_dyn.reset(seed=42)
        env_dyn.slip_prob = 0.0  # Eliminate slip for deterministic collision test
        env_dyn.robot_pos = (5, 5)
        # Clear shelves around test spot
        env_dyn.static_grid[5, 5] = CELL_EMPTY
        env_dyn.static_grid[5, 6] = CELL_EMPTY

        # Place a dynamic obstacle directly to the right (5, 6)
        dyn_ob = DynamicObstacle(pos=(5, 6), heading=(0, 0))
        env_dyn.dynamic_obstacles = [dyn_ob]

        initial_collisions = env_dyn.collisions
        obs, reward, terminated, truncated, info = env_dyn.step(3)  # Move Right towards (5, 6)
        assert env_dyn.robot_pos == (5, 5), "Robot moved into dynamic obstacle"
        assert env_dyn.collisions == initial_collisions + 1
        assert reward <= -11.0

    def test_full_pickup_to_delivery_lifecycle(self):
        """4. Full pickup-to-delivery lifecycle (target coordinates switch, bonuses, terminated=True)."""
        env = WarehouseEnv(level=1)
        env.reset(seed=42)

        # Setup custom positions in open grid
        env.robot_pos = (2, 2)
        env.package_pos = (2, 3)
        env.delivery_pos = (2, 4)
        env.has_package = False

        # Verify active target is package initially
        obs = env._get_obs()
        norm = float(env.grid_size)
        assert obs[2] == pytest.approx(env.package_pos[0] / norm)
        assert obs[3] == pytest.approx(env.package_pos[1] / norm)
        assert obs[4] == 0.0

        # Step Right -> pickup package
        # Base (-1) + Progress toward package (+2 * 1) + Pickup bonus (+20) = +21.0
        obs, reward, terminated, truncated, info = env.step(3)  # Right
        assert env.robot_pos == (2, 3)
        assert env.has_package is True
        assert reward == pytest.approx(21.0)
        assert not terminated
        assert not truncated

        # Target should now switch to delivery station (2, 4)
        assert obs[2] == pytest.approx(env.delivery_pos[0] / norm)
        assert obs[3] == pytest.approx(env.delivery_pos[1] / norm)
        assert obs[4] == 1.0

        # Step Right -> complete delivery
        # Base (-1) + Delivery bonus (+100) = +99.0
        obs, reward, terminated, truncated, info = env.step(3)  # Right
        assert env.robot_pos == (2, 4)
        assert reward == pytest.approx(99.0)
        assert terminated is True
        assert truncated is False

    def test_fog_of_war_masking(self):
        """5. Fog-of-War masking (get_perceived_grid() hides obstacles outside 7x7 and reveals inside)."""
        env = WarehouseEnv(level=4)
        env.reset(seed=42)

        env.robot_pos = (10, 10)
        # Inside sensor radius (|dr| <= 3 and |dc| <= 3)
        dyn_inside = DynamicObstacle(pos=(10, 12), heading=(0, 1))
        # Outside sensor radius
        dyn_outside = DynamicObstacle(pos=(10, 16), heading=(0, 1))
        env.dynamic_obstacles = [dyn_inside, dyn_outside]

        full_grid = env.get_full_grid()
        perceived_grid = env.get_perceived_grid()

        # Both exist on ground truth full grid
        assert full_grid[10, 12] == CELL_DYNAMIC
        assert full_grid[10, 16] == CELL_DYNAMIC

        # Only dyn_inside is visible on perceived grid
        assert perceived_grid[10, 12] == CELL_DYNAMIC
        assert perceived_grid[10, 16] != CELL_DYNAMIC
        assert perceived_grid[10, 16] == env.static_grid[10, 16]

    def test_wait_penalty_streak(self):
        """Verify waiting streak penalty kicks in when consecutive waits > 2."""
        env = WarehouseEnv(level=1)
        env.reset(seed=42)
        env.slip_prob = 0.0

        # Wait 1: -1.0
        _, r1, _, _, _ = env.step(4)
        assert r1 == pytest.approx(-1.0)

        # Wait 2: -1.0
        _, r2, _, _, _ = env.step(4)
        assert r2 == pytest.approx(-1.0)

        # Wait 3 (streak > 2): -1.0 + (-2.0) = -3.0
        _, r3, _, _, _ = env.step(4)
        assert r3 == pytest.approx(-3.0)

    def test_dynamic_obstacle_in_range_helper(self):
        """Verify dynamic_obstacle_in_range Manhattan proximity helper."""
        env = WarehouseEnv(level=4)
        env.reset(seed=42)
        env.robot_pos = (5, 5)
        env.dynamic_obstacles = [DynamicObstacle(pos=(7, 6), heading=(0, 1))]  # dist = 2 + 1 = 3

        assert env.dynamic_obstacle_in_range(radius=3) is True
        assert env.dynamic_obstacle_in_range(radius=2) is False
