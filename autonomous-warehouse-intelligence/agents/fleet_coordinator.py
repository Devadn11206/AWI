"""
Centralized Fleet Coordinator & Priority-Based Traffic Deconfliction (Phase 8C).
Orchestrates N=3 AMRs by combining:
1. Space-Time Reservation A* (Global Conflict-Free Macro Routing)
2. Predictive Next-Step Hazard Arbitration
3. Neural Evasion (DDQN Local Hazard Control)
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from environment.fleet_warehouse import MultiAgentWarehouseEnv
from planning.reservation_astar import ReservationTable, space_time_astar
from planning.astar import path_to_action
from agents.dqn_agent import DDQNAgent
from training.config import HYBRID_HAZARD_RADIUS


class FleetCoordinator:
    """
    Coordinates simultaneous multi-AMR navigation with conflict-free space-time routing
    and local neural reactive arbitration.
    """

    def __init__(
        self,
        num_robots: int = 3,
        ddqn_checkpoint: Optional[str] = None,
        hazard_radius: int = HYBRID_HAZARD_RADIUS,
    ):
        self.num_robots = num_robots
        self.hazard_radius = hazard_radius
        self.reservation_table = ReservationTable()

        # Shared pre-trained DDQN policy for local reactive deconfliction
        self.dqn = DDQNAgent()
        if ddqn_checkpoint:
            try:
                self.dqn.load(ddqn_checkpoint)
            except Exception as e:
                print(f"[FleetCoordinator] Warning: Could not load DDQN checkpoint: {e}")

        # Per-robot active trajectory tracking
        self.robot_paths: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(num_robots)}
        self.robot_modes: Dict[int, str] = {i: "RESERVATION_ASTAR" for i in range(num_robots)}

    def plan_fleet(self, env: MultiAgentWarehouseEnv) -> None:
        """
        Plans conflict-free paths for all AMRs in order of priority:
        AMRs carrying packages receive priority over empty AMRs.
        """
        self.reservation_table.clear()

        # Priority sort: Robots with packages first, then by remaining Manhattan distance
        def robot_priority(r_idx: int):
            robot = env.robots[r_idx]
            target = robot.delivery_pos if robot.has_package else robot.target_pos
            dist = abs(robot.pos[0] - target[0]) + abs(robot.pos[1] - target[1])
            # Higher priority = smaller key: has_package=True -> 0, else 1
            pkg_flag = 0 if robot.has_package else 1
            return (pkg_flag, dist, r_idx)

        priority_order = sorted(range(self.num_robots), key=robot_priority)

        # Dynamic obstacles positions to treat as impassable obstacles
        dyn_obstacles = [dyn.pos for dyn in env.dynamic_obstacles]

        for r_idx in priority_order:
            robot = env.robots[r_idx]
            target = robot.delivery_pos if robot.has_package else robot.target_pos

            # Plan in time-expanded space with reservation table
            path = space_time_astar(
                grid=env.static_grid,
                start=robot.pos,
                goal=target,
                reservation_table=self.reservation_table,
                robot_id=r_idx,
                start_time=env.step_count,
                max_time=120,
                dynamic_obstacles=dyn_obstacles,
            )

            self.robot_paths[r_idx] = path
            # Reserve planned space-time trajectory
            if path:
                self.reservation_table.reserve_path(
                    robot_id=r_idx,
                    start_pos=robot.pos,
                    path=path,
                    start_time=env.step_count,
                )

    def select_actions(self, env: MultiAgentWarehouseEnv, obs_dict: Dict[str, np.ndarray]) -> Dict[str, int]:
        """
        Generates actions for all N AMRs:
        1. Checks local dynamic hazards.
        2. IF an unmodelled dynamic obstacle breaches safety radius (r <= 2):
           Invokes DDQN reactive policy for that robot.
        3. ELSE: Follows next step from Space-Time Reservation A* path.
        """
        # Periodic replanning if paths are exhausted or blocked
        needs_replan = any(len(self.robot_paths[i]) == 0 for i in range(self.num_robots))
        if needs_replan or env.step_count % 10 == 0:
            self.plan_fleet(env)

        actions = {}
        for i, robot in enumerate(env.robots):
            obs = obs_dict[f"robot_{i}"]
            rr, rc = robot.pos

            # Check if any dynamic worker threatens immediate collision
            local_hazard = False
            for dyn in env.dynamic_obstacles:
                dr, dc = dyn.pos
                if abs(dr - rr) + abs(dc - rc) <= 2:
                    local_hazard = True
                    break

            if local_hazard:
                # Local neural reactive override
                act = self.dqn.select_action(obs, training=False)
                self.robot_modes[i] = "DDQN_HAZARD"
                actions[f"robot_{i}"] = act
            else:
                path = self.robot_paths[i]
                if len(path) > 0:
                    next_cell = path[0]
                    # Advance path pointer
                    self.robot_paths[i] = path[1:]
                    act = path_to_action(robot.pos, next_cell)
                    self.robot_modes[i] = "RESERVATION_ASTAR"
                    actions[f"robot_{i}"] = act
                else:
                    # Wait action if waiting for replan
                    self.robot_modes[i] = "WAIT"
                    actions[f"robot_{i}"] = 4

        return actions
