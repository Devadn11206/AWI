"""
Unit tests for Multi-AMR Fleet Management (Phase 8).
Validates:
1. MultiAgentWarehouseEnv reset and step synchronization
2. Vertex and edge-swap collision penalty detection
3. ReservationTable space-time booking
4. Space-Time A* conflict avoidance
5. FleetCoordinator multi-agent step execution and task completion
"""

import pytest
import numpy as np
from environment.fleet_warehouse import MultiAgentWarehouseEnv, CELL_WALL
from planning.reservation_astar import ReservationTable, space_time_astar
from agents.fleet_coordinator import FleetCoordinator


class TestFleetSystem:

    def test_multi_agent_env_reset(self):
        """Validates environment initialization with N=3 distinct AMRs."""
        env = MultiAgentWarehouseEnv(num_robots=3, level=4)
        obs, info = env.reset(seed=42)

        assert len(env.robots) == 3
        assert len(obs) == 3
        assert "robot_0" in obs and "robot_1" in obs and "robot_2" in obs

        # Ensure all robots start at distinct positions
        positions = [r.pos for r in env.robots]
        assert len(set(positions)) == 3, "Robots must spawn in distinct cells"

        # Observation dimension check
        assert obs["robot_0"].shape == (54,)

    def test_reservation_table_vertex_and_edge_blocking(self):
        """Verifies reservation table blocks both vertex overlap and head-on swaps."""
        table = ReservationTable()
        r0_pos = (5, 5)
        r0_path = [(5, 6), (5, 7)]

        table.reserve_path(robot_id=0, start_pos=r0_pos, path=r0_path, start_time=0)

        # Robot 1 checks vertex at (5, 6) at t=1 -> Should be reserved
        assert table.is_vertex_reserved((5, 6), time_step=1, robot_id=1) is True
        # Robot 0 itself should not be blocked by its own reservation
        assert table.is_vertex_reserved((5, 6), time_step=1, robot_id=0) is False

        # Robot 1 checks head-on edge swap: moving from (5, 6) to (5, 5) at t=0 -> Should be blocked!
        assert table.is_edge_reserved(from_pos=(5, 6), to_pos=(5, 5), time_step=0, robot_id=1) is True

    def test_space_time_astar_avoids_booked_vertices(self):
        """Verifies space-time A* avoids cells booked by higher-priority AMR."""
        grid = np.zeros((10, 10), dtype=np.int32)
        table = ReservationTable()

        # Robot 0 reserves corridor (5, 4) -> (5, 5) -> (5, 6) at times 1, 2, 3
        table.reserve_path(robot_id=0, start_pos=(5, 3), path=[(5, 4), (5, 5), (5, 6)], start_time=0)

        # Robot 1 wants to cross from (4, 5) to (6, 5) starting at t=0
        path = space_time_astar(
            grid=grid,
            start=(4, 5),
            goal=(6, 5),
            reservation_table=table,
            robot_id=1,
            start_time=0,
            max_time=20,
        )

        assert len(path) > 0
        # Check that robot 1 does NOT occupy (5, 5) at t=2
        for t_idx, step in enumerate(path):
            t = t_idx + 1
            if step == (5, 5):
                assert t != 2, f"Conflict detected! Robot 1 occupied (5, 5) at t={t}"

    def test_fleet_coordinator_step_execution(self):
        """Tests end-to-end multi-agent step execution and task progression."""
        env = MultiAgentWarehouseEnv(num_robots=3, level=4, max_steps=50)
        obs, _ = env.reset(seed=100)

        coordinator = FleetCoordinator(num_robots=3)
        coordinator.plan_fleet(env)

        # Verify all 3 robots received planned trajectories
        assert len(coordinator.robot_paths[0]) > 0
        assert len(coordinator.robot_paths[1]) > 0
        assert len(coordinator.robot_paths[2]) > 0

        # Step simulation for 20 joint steps
        for step in range(20):
            actions = coordinator.select_actions(env, obs)
            assert len(actions) == 3
            obs, rewards, term, trunc, info = env.step(actions)
            if all(trunc.values()):
                break

        assert env.step_count == 20
        assert "total_fleet_deliveries" in info
        assert "total_inter_robot_collisions" in info
