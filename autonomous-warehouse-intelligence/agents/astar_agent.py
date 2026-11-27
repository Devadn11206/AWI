"""
Fog-of-War A* Agent for Autonomous Warehouse Intelligence (AWI).
"""

from typing import List, Tuple
from environment.warehouse import WarehouseEnv
from planning.astar import astar_search, path_to_action


class AStarAgent:
    """
    Classical path planning agent operating under partial observability.
    Uses A* on the perceived grid layout, replanning at every timestep.
    """

    def __init__(self, avoid_dynamic: bool = True):
        self.avoid_dynamic = avoid_dynamic
        self.last_path: List[Tuple[int, int]] = []

    def select_action(self, env: WarehouseEnv, training: bool = False) -> int:
        """
        Queries env.get_perceived_grid() to plan a path from robot_pos to active target.
        Stores the planned path in self.last_path.
        Returns the action corresponding to the first step, or 4 (Wait) if blocked.
        Accepts optional training flag for interface compatibility with RL agents.
        """
        perceived_grid = env.get_perceived_grid()
        start = env.robot_pos
        goal = env.delivery_pos if env.has_package else env.package_pos

        if start == goal:
            self.last_path = []
            return 4  # Wait

        path = astar_search(
            perceived_grid,
            start=start,
            goal=goal,
            avoid_dynamic=self.avoid_dynamic,
        )

        self.last_path = path

        if not path:
            # Temporarily blocked or no valid path found: wait
            return 4  # Wait

        # Next cell in the planned path
        next_cell = path[0]
        return path_to_action(start, next_cell)
