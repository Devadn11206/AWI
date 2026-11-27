"""
Multi-Agent Warehouse Simulation Environment (Phase 8A).
Supports N=3 autonomous mobile robots (AMRs) operating simultaneously with
dynamic task reassignment, peer sensing, vertex/swap collision enforcement,
and fleet throughput tracking.
"""

from typing import Any, Dict, List, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from environment.warehouse import (
    WarehouseEnv,
    DynamicObstacle,
    CELL_EMPTY,
    CELL_WALL,
    CELL_PACKAGE,
    CELL_DELIVERY,
    CELL_DYNAMIC,
    ACTION_DELTAS,
)


class AMRState:
    """State tracking for an individual AMR in the fleet."""

    def __init__(self, robot_id: int, pos: Tuple[int, int]):
        self.robot_id = robot_id
        self.pos = pos
        self.has_package = False
        self.assigned_pkg_id: Optional[int] = None
        self.delivery_pos: Tuple[int, int] = (0, 0)
        self.target_pos: Tuple[int, int] = (0, 0)
        self.total_reward: float = 0.0
        self.deliveries_completed: int = 0
        self.collisions: int = 0
        self.done: bool = False


class PackageTask:
    """Represents a discrete pickup-delivery mission."""

    def __init__(self, task_id: int, pickup_pos: Tuple[int, int], delivery_pos: Tuple[int, int]):
        self.task_id = task_id
        self.pickup_pos = pickup_pos
        self.delivery_pos = delivery_pos
        self.claimed_by: Optional[int] = None
        self.completed: bool = False


class MultiAgentWarehouseEnv(gym.Env):
    """
    Simultaneous Multi-AMR Warehouse Simulation Environment.
    - Default N=3 robots.
    - Active package mission queue.
    - Peer sensing: AMRs observe peer robots in their 7x7 FoW sensor window.
    - Collision dynamics: static walls (-5.0), dynamic workers (-10.0), inter-robot (-15.0),
      and edge vertex-swap collisions (-15.0).
    - Delivery bonus (+100.0) with continuous task replenishment to measure Fleet Throughput.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        num_robots: int = 3,
        num_tasks: int = 3,
        level: int = 4,
        max_steps: int = 250,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.num_robots = num_robots
        self.num_tasks = num_tasks
        self.level = level
        self.max_steps = max_steps
        self.render_mode = render_mode

        # Base single-agent environment instance for layout generation and grid metrics
        self.base_env = WarehouseEnv(level=level, max_steps=max_steps)
        self.grid_size = self.base_env.grid_size
        self.static_grid = self.base_env.static_grid.copy()
        self.slip_prob = self.base_env.slip_prob
        self.dynamic_obstacles: List[DynamicObstacle] = []

        self.robots: List[AMRState] = []
        self.tasks: List[PackageTask] = []
        self.step_count = 0
        self.total_fleet_deliveries = 0
        self.total_inter_robot_collisions = 0
        self.total_obstacle_collisions = 0

        self.action_space = spaces.Dict(
            {f"robot_{i}": spaces.Discrete(5) for i in range(self.num_robots)}
        )

        # 54-dim observation space per robot:
        # [0..48]: 7x7 FoW flattened patch
        # [49]: has_package (0.0 or 1.0)
        # [50]: norm target dr
        # [51]: norm target dc
        # [52]: peer AMR count in FoW
        # [53]: nearest peer distance normalized
        self.observation_space = spaces.Dict(
            {
                f"robot_{i}": spaces.Box(
                    low=-1.0, high=1.0, shape=(54,), dtype=np.float32
                )
                for i in range(self.num_robots)
            }
        )

        self._rng = np.random.default_rng(42)

    def _get_free_cells(self, exclude: set) -> List[Tuple[int, int]]:
        """Returns all passable cells not in static walls or exclude set."""
        free = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                if self.static_grid[r, c] == CELL_EMPTY and (r, c) not in exclude:
                    free.append((r, c))
        return free

    def _spawn_new_task(self, task_id: int, occupied_positions: set) -> PackageTask:
        """Spawns a new package task in a valid free corridor cell."""
        free_cells = self._get_free_cells(occupied_positions)
        if len(free_cells) < 2:
            pickup = (0, 0)
            delivery = (self.grid_size - 1, self.grid_size - 1)
        else:
            idx = self._rng.choice(len(free_cells), size=2, replace=False)
            pickup = free_cells[idx[0]]
            delivery = free_cells[idx[1]]
        return PackageTask(task_id=task_id, pickup_pos=pickup, delivery_pos=delivery)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Resets the fleet environment to initial conditions."""
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Reset base env layout and dynamic workers
        self.base_env.reset(seed=seed)
        self.static_grid = self.base_env.static_grid.copy()
        self.dynamic_obstacles = [
            DynamicObstacle(pos=dyn.pos, heading=dyn.heading)
            for dyn in self.base_env.dynamic_obstacles
        ]

        self.step_count = 0
        self.total_fleet_deliveries = 0
        self.total_inter_robot_collisions = 0
        self.total_obstacle_collisions = 0

        # Occupied set for spawn positioning
        occupied: set[Tuple[int, int]] = set()
        for dyn in self.dynamic_obstacles:
            occupied.add(dyn.pos)

        # Spawn initial packages & delivery points
        self.tasks = []
        for tid in range(self.num_tasks):
            task = self._spawn_new_task(tid, occupied)
            self.tasks.append(task)
            occupied.add(task.pickup_pos)
            occupied.add(task.delivery_pos)

        # Spawn N robots at distinct free corridor positions
        self.robots = []
        free_cells = self._get_free_cells(occupied)
        if len(free_cells) < self.num_robots:
            free_cells = self._get_free_cells(set())
        
        # Select spread-out positions
        chosen_indices = self._rng.choice(len(free_cells), size=self.num_robots, replace=False)
        for i, idx in enumerate(chosen_indices):
            start_pos = free_cells[idx]
            amr = AMRState(robot_id=i, pos=start_pos)
            self.robots.append(amr)
            occupied.add(start_pos)

        # Initial greedy task assignment
        self._assign_unclaimed_tasks()

        obs = self._get_observations()
        info = self._get_info()
        return obs, info

    def _assign_unclaimed_tasks(self) -> None:
        """Assigns idle AMRs to nearest unclaimed package tasks."""
        for robot in self.robots:
            if robot.assigned_pkg_id is None:
                # Find best unclaimed task
                best_task: Optional[PackageTask] = None
                best_dist = float("inf")
                for task in self.tasks:
                    if task.claimed_by is None and not task.completed:
                        dist = abs(robot.pos[0] - task.pickup_pos[0]) + abs(robot.pos[1] - task.pickup_pos[1])
                        if dist < best_dist:
                            best_dist = dist
                            best_task = task
                if best_task is not None:
                    best_task.claimed_by = robot.robot_id
                    robot.assigned_pkg_id = best_task.task_id
                    robot.target_pos = best_task.pickup_pos
                    robot.delivery_pos = best_task.delivery_pos
                    robot.has_package = False
                else:
                    # If all claimed, set target to delivery or current pos
                    robot.target_pos = robot.pos

    def _get_fow_patch(self, robot_idx: int) -> np.ndarray:
        """
        Extracts 7x7 egocentric observation grid for robot_idx.
        Includes walls, dynamic workers, packages, delivery, and peer AMRs.
        """
        robot = self.robots[robot_idx]
        rr, rc = robot.pos
        patch = np.zeros((7, 7), dtype=np.float32)

        # Fill walls
        for r_offset in range(-3, 4):
            for c_offset in range(-3, 4):
                gr, gc = rr + r_offset, rc + c_offset
                pr, pc = r_offset + 3, c_offset + 3
                if 0 <= gr < self.grid_size and 0 <= gc < self.grid_size:
                    if self.static_grid[gr, gc] == CELL_WALL:
                        patch[pr, pc] = 1.0  # Wall / Shelf
                else:
                    patch[pr, pc] = 1.0  # Boundary as wall

        # Dynamic obstacles in sensor range
        for dyn in self.dynamic_obstacles:
            dr, dc = dyn.pos
            if abs(dr - rr) <= 3 and abs(dc - rc) <= 3:
                patch[dr - rr + 3, dc - rc + 3] = 4.0

        # Tasks (pickup & delivery) in sensor range
        for task in self.tasks:
            if not task.completed:
                pr, pc = task.pickup_pos
                if abs(pr - rr) <= 3 and abs(pc - rc) <= 3:
                    patch[pr - rr + 3, pc - rc + 3] = 2.0
                dr, dc = task.delivery_pos
                if abs(dr - rr) <= 3 and abs(dc - rc) <= 3:
                    patch[dr - rr + 3, dc - rc + 3] = 3.0

        # Peer AMRs in sensor range
        for peer in self.robots:
            if peer.robot_id != robot_idx:
                pr, pc = peer.pos
                if abs(pr - rr) <= 3 and abs(pc - rc) <= 3:
                    patch[pr - rr + 3, pc - rc + 3] = 4.0  # Represent peer AMRs as dynamic agents

        return patch

    def _get_observations(self) -> Dict[str, np.ndarray]:
        """Constructs 54-dim observation vectors for all AMRs."""
        obs_dict = {}
        for i, robot in enumerate(self.robots):
            fow_patch = self._get_fow_patch(i).flatten()  # 49 values
            # Normalize patch
            patch_norm = (fow_patch / 4.0).astype(np.float32)

            has_pkg = 1.0 if robot.has_package else 0.0

            # Target position relative vector
            target = robot.delivery_pos if robot.has_package else robot.target_pos
            dr = float(target[0] - robot.pos[0]) / max(1, self.grid_size)
            dc = float(target[1] - robot.pos[1]) / max(1, self.grid_size)

            # Peer proximity metrics
            peer_count = 0.0
            min_peer_dist = 1.0
            for peer in self.robots:
                if peer.robot_id != i:
                    pdist = abs(peer.pos[0] - robot.pos[0]) + abs(peer.pos[1] - robot.pos[1])
                    if pdist <= 6:
                        peer_count += 1.0
                    min_peer_dist = min(min_peer_dist, float(pdist) / (2.0 * self.grid_size))

            vec = np.zeros(54, dtype=np.float32)
            vec[:49] = patch_norm
            vec[49] = has_pkg
            vec[50] = np.clip(dr, -1.0, 1.0)
            vec[51] = np.clip(dc, -1.0, 1.0)
            vec[52] = peer_count / float(max(1, self.num_robots - 1))
            vec[53] = min_peer_dist
            obs_dict[f"robot_{i}"] = vec

        return obs_dict

    def _get_info(self) -> Dict[str, Any]:
        """Constructs environment telemetry."""
        return {
            "step_count": self.step_count,
            "total_fleet_deliveries": self.total_fleet_deliveries,
            "total_inter_robot_collisions": self.total_inter_robot_collisions,
            "total_obstacle_collisions": self.total_obstacle_collisions,
            "robot_positions": [r.pos for r in self.robots],
            "robot_deliveries": [r.deliveries_completed for r in self.robots],
            "active_tasks": len([t for t in self.tasks if not t.completed]),
        }

    def step(
        self, actions: Dict[str, int]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict[str, Any]]:
        """
        Executes one joint step across all AMRs.
        Resolves vertex collisions and edge-swaps simultaneously.
        """
        self.step_count += 1
        rewards: Dict[str, float] = {f"robot_{i}": -0.1 for i in range(self.num_robots)}  # Base time penalty
        terminated: Dict[str, bool] = {f"robot_{i}": False for i in range(self.num_robots)}
        truncated: Dict[str, bool] = {
            f"robot_{i}": self.step_count >= self.max_steps for i in range(self.num_robots)
        }

        # 1. Update dynamic worker positions
        for dyn in self.dynamic_obstacles:
            r, c = dyn.pos
            dr, dc = dyn.heading
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size and self.static_grid[nr, nc] == CELL_EMPTY:
                dyn.pos = (nr, nc)
            else:
                # Bounce in opposite direction
                dyn.heading = (-dr, -dc)
                dyn.pos = (max(0, min(self.grid_size - 1, r - dr)), max(0, min(self.grid_size - 1, c - dc)))

        # 2. Determine intended next positions with stochastic wheel slip
        old_positions = [r.pos for r in self.robots]
        intended_positions = []

        for i, robot in enumerate(self.robots):
            act = actions.get(f"robot_{i}", 4)
            # Stochastic slip (5% chance to wait instead of moving)
            if self.slip_prob > 0.0 and act != 4 and self._rng.random() < self.slip_prob:
                act = 4

            delta = ACTION_DELTAS.get(act, (0, 0))
            cand_r = robot.pos[0] + delta[0]
            cand_c = robot.pos[1] + delta[1]

            # Wall or boundary collision check
            if not (0 <= cand_r < self.grid_size and 0 <= cand_c < self.grid_size) or self.static_grid[cand_r, cand_c] == CELL_WALL:
                # Wall hit
                intended_positions.append(robot.pos)
                rewards[f"robot_{i}"] -= 5.0
                robot.collisions += 1
                self.total_obstacle_collisions += 1
            else:
                intended_positions.append((cand_r, cand_c))

        # 3. Detect vertex collisions (two robots targeting same cell) and edge swaps (A->B and B->A)
        final_positions = list(intended_positions)
        collision_flags = [False] * self.num_robots

        # Check vertex collisions: count occurrences of each intended cell
        cell_counts: Dict[Tuple[int, int], List[int]] = {}
        for i, pos in enumerate(intended_positions):
            cell_counts.setdefault(pos, []).append(i)

        for pos, claimants in cell_counts.items():
            if len(claimants) > 1:
                # Collision: robots collide!
                for c_idx in claimants:
                    collision_flags[c_idx] = True
                    rewards[f"robot_{c_idx}"] -= 15.0
                    self.robots[c_idx].collisions += 1
                    self.total_inter_robot_collisions += 1
                    # Keep robots at their original positions
                    final_positions[c_idx] = old_positions[c_idx]

        # Check edge swaps (head-on collision between pair i and j)
        for i in range(self.num_robots):
            for j in range(i + 1, self.num_robots):
                if (
                    intended_positions[i] == old_positions[j]
                    and intended_positions[j] == old_positions[i]
                    and intended_positions[i] != old_positions[i]
                ):
                    # Edge swap detected
                    collision_flags[i] = True
                    collision_flags[j] = True
                    rewards[f"robot_{i}"] -= 15.0
                    rewards[f"robot_{j}"] -= 15.0
                    self.robots[i].collisions += 1
                    self.robots[j].collisions += 1
                    self.total_inter_robot_collisions += 2
                    final_positions[i] = old_positions[i]
                    final_positions[j] = old_positions[j]

        # 4. Check dynamic worker collisions
        dyn_positions = {dyn.pos for dyn in self.dynamic_obstacles}
        for i in range(self.num_robots):
            if final_positions[i] in dyn_positions:
                rewards[f"robot_{i}"] -= 10.0
                self.robots[i].collisions += 1
                self.total_obstacle_collisions += 1

        # 5. Commit robot positions & update task progress
        for i, robot in enumerate(self.robots):
            robot.pos = final_positions[i]

            # Check package pickup
            if robot.assigned_pkg_id is not None:
                task = next((t for t in self.tasks if t.task_id == robot.assigned_pkg_id), None)
                if task and not robot.has_package and robot.pos == task.pickup_pos:
                    robot.has_package = True
                    rewards[f"robot_{i}"] += 20.0  # Pickup reward

                # Check delivery dropoff
                if task and robot.has_package and robot.pos == task.delivery_pos:
                    robot.has_package = False
                    task.completed = True
                    robot.deliveries_completed += 1
                    self.total_fleet_deliveries += 1
                    rewards[f"robot_{i}"] += 100.0  # Delivery reward
                    robot.assigned_pkg_id = None

                    # Replenish with a new package mission
                    occupied_now = {r.pos for r in self.robots}
                    new_task = self._spawn_new_task(len(self.tasks), occupied_now)
                    self.tasks.append(new_task)

        # 6. Reassign idle robots
        self._assign_unclaimed_tasks()

        obs = self._get_observations()
        info = self._get_info()
        return obs, rewards, terminated, truncated, info
