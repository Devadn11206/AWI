"""
Space-Time Reservation Table and Time-Expanded A* Search (Phase 8B).
Coordinates multi-AMR paths by booking (x, y, t) vertices and edge transitions (u, v, t) -> (v, u, t+1),
guaranteeing conflict-free fleet trajectories under prioritized coordination.
"""

from typing import Dict, List, Optional, Set, Tuple
import heapq
import numpy as np

from planning.astar import manhattan_heuristic, path_to_action


class ReservationTable:
    """
    Centralized 4D Space-Time Reservation Table for Multi-AMR Fleet Management.
    Tracks:
    - Vertex reservations: (r, c, t) -> robot_id
    - Edge swap reservations: ((r1, c1), (r2, c2), t) -> robot_id
    """

    def __init__(self):
        # Maps (r, c, t) -> robot_id
        self.vertex_reservations: Dict[Tuple[int, int, int], int] = {}
        # Maps ((r1, c1), (r2, c2), t) -> robot_id
        self.edge_reservations: Dict[Tuple[Tuple[int, int], Tuple[int, int], int], int] = {}

    def is_vertex_reserved(self, pos: Tuple[int, int], time_step: int, robot_id: int) -> bool:
        """Checks if a vertex (r, c) is booked by another AMR at time_step."""
        key = (pos[0], pos[1], time_step)
        if key in self.vertex_reservations and self.vertex_reservations[key] != robot_id:
            return True
        return False

    def is_edge_reserved(
        self, from_pos: Tuple[int, int], to_pos: Tuple[int, int], time_step: int, robot_id: int
    ) -> bool:
        """
        Checks for head-on edge swaps.
        If another robot traverses from to_pos -> from_pos at time_step, collision occurs!
        """
        reverse_edge = (to_pos, from_pos, time_step)
        if reverse_edge in self.edge_reservations and self.edge_reservations[reverse_edge] != robot_id:
            return True
        return False

    def reserve_path(self, robot_id: int, start_pos: Tuple[int, int], path: List[Tuple[int, int]], start_time: int = 0) -> None:
        """Reserves vertices and edges for the full planned trajectory."""
        curr = start_pos
        self.vertex_reservations[(curr[0], curr[1], start_time)] = robot_id

        for t_idx, nxt in enumerate(path):
            t = start_time + t_idx + 1
            # Vertex reservation at destination
            self.vertex_reservations[(nxt[0], nxt[1], t)] = robot_id
            # Edge reservation from curr -> nxt at time t-1
            self.edge_reservations[(curr, nxt, t - 1)] = robot_id
            curr = nxt

    def clear_robot(self, robot_id: int) -> None:
        """Removes all space-time bookings made by a specific AMR."""
        self.vertex_reservations = {
            k: v for k, v in self.vertex_reservations.items() if v != robot_id
        }
        self.edge_reservations = {
            k: v for k, v in self.edge_reservations.items() if v != robot_id
        }

    def clear(self) -> None:
        """Wipes the reservation table completely."""
        self.vertex_reservations.clear()
        self.edge_reservations.clear()


def space_time_astar(
    grid: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    reservation_table: ReservationTable,
    robot_id: int,
    start_time: int = 0,
    max_time: int = 150,
    dynamic_obstacles: Optional[List[Tuple[int, int]]] = None,
) -> List[Tuple[int, int]]:
    """
    Time-Expanded Space-Time A* Search.
    Nodes are (r, c, t). Actions include cardinal moves: Up, Down, Left, Right and Wait (0, 0).
    Guarantees avoidance of static walls, known dynamic obstacles, and all prior fleet space-time reservations.
    """
    if start == goal:
        return []

    rows, cols = grid.shape
    dyn_set = set(dynamic_obstacles) if dynamic_obstacles else set()

    # Priority queue: (f_score, tie_breaker, r, c, t)
    counter = 0
    open_heap = []
    h_start = manhattan_heuristic(start, goal)
    heapq.heappush(open_heap, (h_start, counter, start[0], start[1], start_time))

    came_from: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
    g_score: Dict[Tuple[int, int, int], float] = {(start[0], start[1], start_time): 0.0}

    # Allowed moves: cardinal + wait
    actions = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]

    while open_heap:
        f, _, r, c, t = heapq.heappop(open_heap)
        curr = (r, c)

        if curr == goal:
            # Path reconstructed from time-expanded nodes
            path = []
            curr_node = (r, c, t)
            while curr_node in came_from:
                prev_node = came_from[curr_node]
                path.append((curr_node[0], curr_node[1]))
                curr_node = prev_node
            path.reverse()
            return path

        if t >= start_time + max_time:
            continue

        curr_g = g_score[(r, c, t)]

        for dr, dc in actions:
            nr, nc = r + dr, c + dc
            nt = t + 1
            nxt = (nr, nc)

            # 1. Bounds check
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue

            # 2. Static wall check
            if grid[nr, nc] == 1:
                continue

            # 3. Dynamic obstacle check at t+1
            if nxt in dyn_set:
                continue

            # 4. Space-Time Vertex Reservation check
            if reservation_table.is_vertex_reserved(nxt, nt, robot_id):
                continue

            # 5. Space-Time Edge Swap Reservation check
            if reservation_table.is_edge_reserved(curr, nxt, t, robot_id):
                continue

            tentative_g = curr_g + (1.0 if (dr != 0 or dc != 0) else 1.2)  # Slight cost on wait to prefer motion
            state_key = (nr, nc, nt)

            if state_key not in g_score or tentative_g < g_score[state_key]:
                came_from[state_key] = (r, c, t)
                g_score[state_key] = tentative_g
                h = manhattan_heuristic(nxt, goal)
                counter += 1
                heapq.heappush(open_heap, (tentative_g + h, counter, nr, nc, nt))

    return []
