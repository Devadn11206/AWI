"""
Unit tests for classical A* search algorithm and AStarAgent baseline.
"""

import numpy as np
import pytest
from planning.astar import astar_search, path_to_action
from agents.astar_agent import AStarAgent
from environment.warehouse import (
    WarehouseEnv,
    CELL_EMPTY,
    CELL_WALL,
    CELL_DYNAMIC,
)


class TestAStarPlanner:
    """Tests verifying shortest-path optimality, avoidance, and agent lifecycle."""

    def test_shortest_path_optimality_around_shelves(self):
        """Verify A* finds the optimal shortest path around a shelf barrier."""
        # 5x5 grid with vertical shelf in column 2, row 0 to 3 (opening at row 4)
        grid = np.zeros((5, 5), dtype=np.int32)
        grid[0:4, 2] = CELL_WALL

        start = (1, 1)
        goal = (1, 3)

        path = astar_search(grid, start=start, goal=goal)

        # Expected path goes down to row 4, crosses column 2, goes up to (1, 3)
        assert len(path) > 0
        assert path[-1] == goal
        assert start not in path

        # Check no path cell collides with wall
        for r, c in path:
            assert grid[r, c] != CELL_WALL

        # Path length: down from (1,1) to (4,1) [3 steps], right to (4,3) [2 steps], up to (1,3) [3 steps] = 8 steps
        assert len(path) == 8

    def test_obstacle_avoidance_when_avoid_dynamic_true(self):
        """Verify dynamic obstacles (4) are avoided when avoid_dynamic=True."""
        # 3x3 open grid
        grid = np.zeros((3, 3), dtype=np.int32)
        start = (1, 0)
        goal = (1, 2)

        # Direct path (1, 1) has dynamic obstacle
        grid[1, 1] = CELL_DYNAMIC

        # With avoid_dynamic=True, must detour around (1, 1)
        path_avoid = astar_search(grid, start, goal, avoid_dynamic=True)
        assert (1, 1) not in path_avoid
        assert path_avoid[-1] == goal
        assert len(path_avoid) == 4  # e.g., (0,0) -> (0,1) -> (0,2) -> (1,2)

        # With avoid_dynamic=False, should take direct route through (1, 1)
        path_direct = astar_search(grid, start, goal, avoid_dynamic=False)
        assert (1, 1) in path_direct
        assert len(path_direct) == 2  # (1, 1) -> (1, 2)

    def test_graceful_empty_return_when_walled_off(self):
        """Verify A* returns [] gracefully when goal is completely unreachable."""
        grid = np.zeros((5, 5), dtype=np.int32)
        # Completely surround goal (2, 2) with walls
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr, dc) != (0, 0):
                    grid[2 + dr, 2 + dc] = CELL_WALL

        path = astar_search(grid, start=(0, 0), goal=(2, 2))
        assert path == []

    def test_path_to_action_mapping(self):
        """Verify mapping of relative step deltas to Discrete actions."""
        # Up (-1, 0) -> 0
        assert path_to_action((2, 2), (1, 2)) == 0
        # Down (1, 0) -> 1
        assert path_to_action((2, 2), (3, 2)) == 1
        # Left (0, -1) -> 2
        assert path_to_action((2, 2), (2, 1)) == 2
        # Right (0, 1) -> 3
        assert path_to_action((2, 2), (2, 3)) == 3
        # Same cell (0, 0) -> 4 (Wait)
        assert path_to_action((2, 2), (2, 2)) == 4

    def test_astar_agent_end_to_end_delivery_level_2(self):
        """Verify AStarAgent completes full delivery task on Level 2 (shelves, no dynamic obstacles)."""
        env = WarehouseEnv(level=2)
        agent = AStarAgent(avoid_dynamic=True)

        obs, info = env.reset(seed=123)
        done = False
        step = 0
        max_steps = 300

        while not done and step < max_steps:
            action = agent.select_action(env)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1

        assert terminated is True, f"AStarAgent failed to complete delivery in {step} steps on Level 2"
        assert env.has_package is True
        assert env.robot_pos == env.delivery_pos
        assert env.collisions == 0
