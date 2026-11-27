"""
Hybrid A* + Double DQN Arbitration Engine for Autonomous Warehouse Intelligence (AWI).
Combines global topological graph planning (A*) with predictive collision arbitration
and neural reactive obstacle evasion (DDQN).
"""

from typing import List, Optional, Tuple, Union
from pathlib import Path
import numpy as np

from environment.warehouse import WarehouseEnv, CELL_WALL
from agents.astar_agent import AStarAgent
from agents.dqn_agent import DDQNAgent
from planning.astar import astar_search, path_to_action
from training.config import HYBRID_HAZARD_RADIUS


class HybridAgent:
    """
    Arbitration Engine combining:
    - High-level topological waypoint guidance via A* under partial observability (Fog-of-War).
    - Low-level neural reactive evasion via Double DQN when dynamic obstacles, predicted
      trajectory conflicts, or corridor blockages occur.
    """

    def __init__(
        self,
        state_dim: int = 54,
        action_dim: int = 5,
        hazard_radius: int = HYBRID_HAZARD_RADIUS,
        device: Optional[str] = None,
        avoid_dynamic_in_astar: bool = True,
    ):
        self.hazard_radius = hazard_radius
        self.avoid_dynamic_in_astar = avoid_dynamic_in_astar
        self.planner = AStarAgent(avoid_dynamic=avoid_dynamic_in_astar)
        self.dqn = DDQNAgent(state_dim=state_dim, action_dim=action_dim, device=device)

        self.last_path: List[Tuple[int, int]] = []
        self.last_mode: str = "ASTAR"  # "ASTAR" or "DDQN_HAZARD"
        self.mode_history: List[str] = []
        self.hazard_overrides: int = 0

    def reset_telemetry(self) -> None:
        """Resets arbitration timeline tracking for a new episode."""
        self.mode_history.clear()
        self.hazard_overrides = 0
        self.last_path.clear()
        self.last_mode = "ASTAR"

    def _assess_local_hazard(self, env: WarehouseEnv) -> bool:
        """
        Predictive Hazard & Path-Intersection Detector:
        Inspects dynamic obstacles within the 7x7 Fog-of-War sensor window (|dr|<=3, |dc|<=3).
        Triggers hazard mode if:
          1. A* path is completely blocked (len(last_path) == 0).
          2. Visible worker's current position OR predicted next position lies within Manhattan distance <= 2
             and is not separated by a solid shelf wall along the direct axis.
          3. Visible worker's current position OR predicted next position intersects the next 3 steps of last_path.
          4. Any dynamic obstacle is within self.hazard_radius when no path exists.
        """
        if len(self.last_path) == 0:
            return True

        rr, rc = env.robot_pos
        path_next_3 = set(self.last_path[:3])

        for dyn in env.dynamic_obstacles:
            orow, ocol = dyn.pos
            odr, odc = dyn.heading

            # Check if within 7x7 Fog-of-War sensor window
            if abs(orow - rr) <= 3 and abs(ocol - rc) <= 3:
                pred_pos = (orow + odr, ocol + odc)

                # Condition A: Imminent collision threat within Manhattan distance <= 2
                dist_curr = abs(orow - rr) + abs(ocol - rc)
                dist_pred = abs(pred_pos[0] - rr) + abs(pred_pos[1] - rc)

                if dist_curr <= 2 or dist_pred <= 2:
                    # Check if directly separated by a solid shelf wall
                    wall_separated = False
                    if orow == rr:
                        mid_c = (rc + ocol) // 2
                        if env.static_grid[rr, mid_c] == CELL_WALL:
                            wall_separated = True
                    elif ocol == rc:
                        mid_r = (rr + orow) // 2
                        if env.static_grid[mid_r, rc] == CELL_WALL:
                            wall_separated = True

                    if not wall_separated:
                        return True

                # Condition B: Visible worker's current or predicted cell intersects path ahead
                if (orow, ocol) in path_next_3 or pred_pos in path_next_3:
                    return True

        # Fallback check for proximity helper
        if env.dynamic_obstacle_in_range(radius=self.hazard_radius) and len(self.last_path) <= 1:
            return True

        return False

    def select_action(
        self, env: WarehouseEnv, obs: np.ndarray, training: bool = False
    ) -> int:
        """
        Arbitration Policy:
        1. Query global A* route strictly under Fog-of-War using env.get_perceived_grid().
        2. Evaluate hazard trigger condition using predictive intersection and proximity analysis.
        3. Safe Corridor Mode:
           - Not hazard_detected -> ASTAR mode.
        4. Local Hazard / Congestion Mode:
           - hazard_detected -> DDQN_HAZARD mode.
        """
        perceived_grid = env.get_perceived_grid()
        target = getattr(env, "current_target", env._active_target())

        # If already at target, wait
        if env.robot_pos == target:
            self.last_path = []
            self.last_mode = "ASTAR"
            self.mode_history.append("ASTAR")
            return 4

        # 1. Query global A* route
        self.last_path = astar_search(
            perceived_grid,
            env.robot_pos,
            target,
            avoid_dynamic=self.avoid_dynamic_in_astar,
        )

        # 2. Hazard trigger condition
        hazard_detected = self._assess_local_hazard(env)

        # 3. Safe corridor mode
        if not hazard_detected and len(self.last_path) > 0:
            self.last_mode = "ASTAR"
            self.mode_history.append("ASTAR")
            next_cell = self.last_path[0]
            return path_to_action(env.robot_pos, next_cell)

        # 4. Local hazard / congestion mode
        self.last_mode = "DDQN_HAZARD"
        self.mode_history.append("DDQN_HAZARD")
        self.hazard_overrides += 1
        return self.dqn.select_action(obs, training=training)

    def save(self, filepath: Union[str, Path]) -> None:
        """Delegates model saving directly to self.dqn."""
        self.dqn.save(filepath)

    def load(self, filepath: Union[str, Path]) -> None:
        """Delegates model loading directly to self.dqn."""
        self.dqn.load(filepath)
