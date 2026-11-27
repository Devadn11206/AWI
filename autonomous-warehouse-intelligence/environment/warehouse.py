"""
Autonomous Warehouse Intelligence (AWI) - Warehouse Simulation Environment.
Gymnasium-compatible environment modeling a grid-based warehouse navigation task.
"""

from typing import Any, Dict, List, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np


# Cell Encodings
CELL_EMPTY = 0
CELL_WALL = 1
CELL_PACKAGE = 2
CELL_DELIVERY = 3
CELL_DYNAMIC = 4

# Actions: 0: Up (-1,0), 1: Down (1,0), 2: Left (0,-1), 3: Right (0,1), 4: Wait (0,0)
ACTION_DELTAS = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1),
    4: (0, 0),
}


class DynamicObstacle:
    """Represents a moving warehouse worker or automated mobile robot (AMR)."""

    def __init__(self, pos: Tuple[int, int], heading: Tuple[int, int]):
        self.pos = pos
        # heading is (dr, dc)
        self.heading = heading


class WarehouseEnv(gym.Env):
    """
    Gymnasium environment for autonomous warehouse navigation without LLM dependencies.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    # Level configurations
    LEVEL_CONFIGS = {
        1: {
            "grid_size": 10,
            "has_shelves": False,
            "num_static": 0,
            "num_dynamic": 0,
            "slip_prob": 0.00,
            "max_steps": 200,
        },
        2: {
            "grid_size": 15,
            "has_shelves": True,
            "num_static": 0,
            "num_dynamic": 0,
            "slip_prob": 0.00,
            "max_steps": 300,
        },
        3: {
            "grid_size": 20,
            "has_shelves": True,
            "num_static": 6,
            "num_dynamic": 0,
            "slip_prob": 0.05,
            "max_steps": 400,
        },
        4: {
            "grid_size": 20,
            "has_shelves": True,
            "num_static": 4,
            "num_dynamic": 4,
            "slip_prob": 0.05,
            "max_steps": 400,
        },
        5: {
            "grid_size": 30,
            "has_shelves": True,
            "num_static": 6,
            "num_dynamic": 8,
            "slip_prob": 0.05,
            "max_steps": 600,
        },
    }

    def __init__(
        self,
        level: int = 1,
        render_mode: Optional[str] = None,
        max_steps: Optional[int] = None,
    ):
        super().__init__()
        if level not in self.LEVEL_CONFIGS:
            raise ValueError(f"Invalid level {level}. Supported levels: 1 to 5.")

        self.level = level
        self.render_mode = render_mode
        self.config = self.LEVEL_CONFIGS[level]
        self.grid_size = self.config["grid_size"]
        self.max_steps = max_steps or self.config["max_steps"]
        self.slip_prob = self.config["slip_prob"]

        # Action space: 0: Up, 1: Down, 2: Left, 3: Right, 4: Wait
        self.action_space = spaces.Discrete(5)

        # Observation space:
        # 5 normalized features + 49 local 7x7 patch = 54
        self.observation_space = spaces.Box(
            low=-1.0, high=4.0, shape=(54,), dtype=np.float32
        )

        # Environment state variables
        self.static_grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        self.robot_pos: Tuple[int, int] = (0, 0)
        self.package_pos: Tuple[int, int] = (0, 0)
        self.delivery_pos: Tuple[int, int] = (0, 0)
        self.has_package: bool = False
        self.dynamic_obstacles: List[DynamicObstacle] = []

        self.step_count: int = 0
        self.consecutive_waits: int = 0
        self.collisions: int = 0

    def _manhattan_dist(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def _active_target(self) -> Tuple[int, int]:
        return self.delivery_pos if self.has_package else self.package_pos

    @property
    def current_target(self) -> Tuple[int, int]:
        """Exposes current active target (package_pos before pickup, delivery_pos after)."""
        return self._active_target()

    def _generate_shelves(self) -> np.ndarray:
        """
        Creates structured warehouse aisles:
        Vertical shelf racks with cross-aisles every 5 columns.
        Shelf columns leave top and bottom border rows open for traversal.
        """
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        if not self.config["has_shelves"]:
            return grid

        # Structured aisles: shelf columns with cross aisles every 5 cols
        # Columns where c % 5 != 0 and c % 2 == 1 get shelf blocks,
        # with horizontal cross-aisles every 5 rows.
        for c in range(1, self.grid_size - 1):
            if c % 5 == 0:
                # Main vertical cross-aisle
                continue
            for r in range(1, self.grid_size - 1):
                if r % 5 == 0:
                    # Horizontal cross-aisle
                    continue
                grid[r, c] = CELL_WALL
        return grid

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        self.step_count = 0
        self.consecutive_waits = 0
        self.collisions = 0
        self.has_package = False

        # Build base layout
        self.static_grid = self._generate_shelves()

        # Find all empty traversable positions
        empty_indices = np.argwhere(self.static_grid == CELL_EMPTY)
        # Convert to list of tuples
        empty_positions = [tuple(pos) for pos in empty_indices]

        # Random static obstacles
        num_static = self.config["num_static"]
        if num_static > 0 and len(empty_positions) > num_static:
            chosen_static_indices = self.np_random.choice(
                len(empty_positions), size=num_static, replace=False
            )
            for idx in sorted(chosen_static_indices, reverse=True):
                pos = empty_positions.pop(idx)
                self.static_grid[pos] = CELL_WALL

        # Spawn Robot, Package, Delivery Station (all distinct positions)
        chosen_key_indices = self.np_random.choice(
            len(empty_positions), size=3, replace=False
        )
        # Extract positions
        selected_positions = [empty_positions[i] for i in chosen_key_indices]
        # Remove from empty_positions in descending order
        for idx in sorted(chosen_key_indices, reverse=True):
            empty_positions.pop(idx)

        self.robot_pos = selected_positions[0]
        self.package_pos = selected_positions[1]
        self.delivery_pos = selected_positions[2]

        # Spawn dynamic obstacles
        num_dynamic = self.config["num_dynamic"]
        self.dynamic_obstacles = []
        if num_dynamic > 0 and len(empty_positions) >= num_dynamic:
            dyn_indices = self.np_random.choice(
                len(empty_positions), size=num_dynamic, replace=False
            )
            headings = [(-1, 0), (1, 0), (0, -1), (0, 1)]
            for idx in sorted(dyn_indices, reverse=True):
                pos = empty_positions.pop(idx)
                # Pick a random initial heading
                h_idx = self.np_random.integers(0, 4)
                self.dynamic_obstacles.append(DynamicObstacle(pos, headings[h_idx]))

        observation = self._get_obs()
        info = self._get_info()
        return observation, info

    def _get_obs(self) -> np.ndarray:
        """
        Constructs the (54,) observation:
        5 normalized state features + 49 flattened values from 7x7 local window.
        """
        r_r, r_c = self.robot_pos
        t_r, t_c = self._active_target()
        norm_scale = float(self.grid_size)

        state_feats = [
            r_r / norm_scale,
            r_c / norm_scale,
            t_r / norm_scale,
            t_c / norm_scale,
            1.0 if self.has_package else 0.0,
        ]

        full_grid = self.get_full_grid()
        # 7x7 window centered at robot_pos (dr in -3..3, dc in -3..3)
        window = np.full((7, 7), fill_value=CELL_WALL, dtype=np.float32)
        for i, dr in enumerate(range(-3, 4)):
            for j, dc in enumerate(range(-3, 4)):
                nr, nc = r_r + dr, r_c + dc
                if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                    window[i, j] = float(full_grid[nr, nc])

        flat_window = window.flatten()
        obs = np.concatenate([np.array(state_feats, dtype=np.float32), flat_window])
        return obs.astype(np.float32)

    def _get_info(self) -> Dict[str, Any]:
        return {
            "step_count": self.step_count,
            "collisions": self.collisions,
            "has_package": self.has_package,
            "robot_pos": self.robot_pos,
            "package_pos": self.package_pos,
            "delivery_pos": self.delivery_pos,
            "dynamic_obstacles": [d.pos for d in self.dynamic_obstacles],
        }

    def dynamic_obstacle_in_range(self, radius: int = 3) -> bool:
        """Returns True if any dynamic obstacle is within Manhattan distance <= radius."""
        for dyn in self.dynamic_obstacles:
            if self._manhattan_dist(self.robot_pos, dyn.pos) <= radius:
                return True
        return False

    def get_full_grid(self) -> np.ndarray:
        """Returns complete ground-truth grid state for visualization."""
        grid = self.static_grid.copy()
        if not self.has_package:
            grid[self.package_pos] = CELL_PACKAGE
        grid[self.delivery_pos] = CELL_DELIVERY
        for dyn in self.dynamic_obstacles:
            grid[dyn.pos] = CELL_DYNAMIC
        return grid

    def get_perceived_grid(self) -> np.ndarray:
        """
        Returns static warehouse layout plus package/delivery positions,
        revealing dynamic obstacles (4) ONLY if they fall within the 7x7 sensor radius
        (|dr| <= 3 and |dc| <= 3 from the robot).
        """
        grid = self.static_grid.copy()
        if not self.has_package:
            grid[self.package_pos] = CELL_PACKAGE
        grid[self.delivery_pos] = CELL_DELIVERY

        r_r, r_c = self.robot_pos
        for dyn in self.dynamic_obstacles:
            d_r, d_c = dyn.pos
            if abs(d_r - r_r) <= 3 and abs(d_c - r_c) <= 3:
                grid[d_r, d_c] = CELL_DYNAMIC
        return grid

    def _move_dynamic_obstacles(self) -> None:
        """
        Directional Patrolling Obstacles:
        - Retain current heading with 80% probability.
        - Otherwise, or if continuation is blocked, choose a valid orthogonal aisle direction.
        - Avoid walls, shelves, robot, package, delivery station, and other dynamic obstacles.
        """
        headings = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        # Collect reserved locations that dynamic obstacles cannot move into
        # Note: dynamically updating occupied positions as they move
        current_occupied = {dyn.pos for dyn in self.dynamic_obstacles}

        for i, dyn in enumerate(self.dynamic_obstacles):
            r, c = dyn.pos
            current_occupied.remove(dyn.pos)

            valid_moves = []
            for h in headings:
                nr, nc = r + h[0], c + h[1]
                if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                    # Check cell type and occupancy
                    if self.static_grid[nr, nc] != CELL_WALL:
                        target = (nr, nc)
                        if (
                            target != self.robot_pos
                            and target != self.package_pos
                            and target != self.delivery_pos
                            and target not in current_occupied
                        ):
                            valid_moves.append(h)

            if not valid_moves:
                # Trapped or no valid moves: stay in place
                current_occupied.add(dyn.pos)
                continue

            # Check if current heading is valid
            chosen_heading = None
            if dyn.heading in valid_moves:
                if self.np_random.random() < 0.80:
                    chosen_heading = dyn.heading
                else:
                    # Choose an alternative valid move if available
                    alternatives = [h for h in valid_moves if h != dyn.heading]
                    if alternatives:
                        chosen_heading = alternatives[
                            self.np_random.integers(0, len(alternatives))
                        ]
                    else:
                        chosen_heading = dyn.heading
            else:
                # Current heading blocked, pick randomly among valid moves
                chosen_heading = valid_moves[
                    self.np_random.integers(0, len(valid_moves))
                ]

            dyn.heading = chosen_heading
            dyn.pos = (r + chosen_heading[0], c + chosen_heading[1])
            current_occupied.add(dyn.pos)

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        reward = -1.0  # Base step penalty
        terminated = False
        truncated = False

        # Track intentional waiting streak
        if action == 4:
            self.consecutive_waits += 1
            if self.consecutive_waits > 2:
                reward -= 2.0  # streak > 2 penalty
        else:
            self.consecutive_waits = 0

        # Previous distance to current active target
        prev_target = self._active_target()
        prev_dist = self._manhattan_dist(self.robot_pos, prev_target)

        # Check wheel slip on movement actions (0-3)
        actual_action = action
        if action in (0, 1, 2, 3) and self.slip_prob > 0.0:
            if self.np_random.random() < self.slip_prob:
                # Wheel slipped: stay in place (does not count as intentional wait)
                actual_action = 4

        # Dynamic obstacle positions before obstacle move
        current_dyn_positions = {dyn.pos for dyn in self.dynamic_obstacles}

        # Calculate attempted robot position
        delta = ACTION_DELTAS[actual_action]
        candidate_pos = (self.robot_pos[0] + delta[0], self.robot_pos[1] + delta[1])

        collision = False
        if actual_action != 4:
            # Check boundary collision
            if not (
                0 <= candidate_pos[0] < self.grid_size
                and 0 <= candidate_pos[1] < self.grid_size
            ):
                collision = True
            # Check wall / shelf collision
            elif self.static_grid[candidate_pos] == CELL_WALL:
                collision = True
            # Check dynamic obstacle collision
            elif candidate_pos in current_dyn_positions:
                collision = True

        if collision:
            reward -= 10.0
            self.collisions += 1
            # Robot stays in place
        else:
            self.robot_pos = candidate_pos

        # Move dynamic obstacles
        self._move_dynamic_obstacles()

        # Check if dynamic obstacle moved into robot's cell
        if any(dyn.pos == self.robot_pos for dyn in self.dynamic_obstacles):
            reward -= 10.0
            self.collisions += 1

        # Package pickup check
        pickup_occurred = False
        if not self.has_package and self.robot_pos == self.package_pos:
            self.has_package = True
            reward += 20.0
            pickup_occurred = True

        # Successful delivery check
        if self.has_package and self.robot_pos == self.delivery_pos:
            reward += 100.0
            terminated = True

        # Potential-based Manhattan progress shaping: +2.0 * (prev_manhattan_dist - new_manhattan_dist)
        if not terminated:
            if pickup_occurred:
                # Robot just reached package_pos: progress toward package was (prev_dist - 0)
                reward += 2.0 * (prev_dist - 0)
            else:
                new_dist = self._manhattan_dist(self.robot_pos, self._active_target())
                reward += 2.0 * (prev_dist - new_dist)

        # Episode timeout check
        if self.step_count >= self.max_steps and not terminated:
            reward -= 50.0
            truncated = True

        observation = self._get_obs()
        info = self._get_info()

        return observation, reward, terminated, truncated, info
