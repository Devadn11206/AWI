"""
Classical A* path planning implementation for warehouse navigation.
"""

from typing import List, Optional, Tuple
import heapq
import numpy as np

# Actions: 0: Up (-1,0), 1: Down (1,0), 2: Left (0,-1), 3: Right (0,1), 4: Wait (0,0)
DELTA_TO_ACTION = {
    (-1, 0): 0,
    (1, 0): 1,
    (0, -1): 2,
    (0, 1): 3,
    (0, 0): 4,
}


def manhattan_heuristic(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
    """Manhattan distance heuristic: |r1 - r2| + |c1 - c2|."""
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def path_to_action(current: Tuple[int, int], next_cell: Tuple[int, int]) -> int:
    """
    Maps adjacent step (dr, dc) to WarehouseEnv discrete actions:
    0: Up (-1, 0), 1: Down (1, 0), 2: Left (0, -1), 3: Right (0, 1), 4: Wait (0, 0).
    """
    dr = next_cell[0] - current[0]
    dc = next_cell[1] - current[1]
    return DELTA_TO_ACTION.get((dr, dc), 4)


def astar_search(
    grid: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    avoid_dynamic: bool = True,
) -> List[Tuple[int, int]]:
    """
    A* algorithm using Manhattan distance heuristic.
    - Treats cell value 1 (walls/shelves) as impassable.
    - Treats cell value 4 (dynamic obstacles) as impassable when avoid_dynamic=True (unless neighbor == goal).
    - Returns an ordered list of (row, col) tuples excluding start, or [] if no collision-free path exists.
    """
    if start == goal:
        return []

    rows, cols = grid.shape
    if not (0 <= start[0] < rows and 0 <= start[1] < cols):
        return []
    if not (0 <= goal[0] < rows and 0 <= goal[1] < cols):
        return []

    # Priority queue stores: (f_score, tie_breaker_counter, current_node)
    counter = 0
    open_heap = []
    start_h = manhattan_heuristic(start, goal)
    heapq.heappush(open_heap, (start_h, counter, start))

    came_from: dict[Tuple[int, int], Tuple[int, int]] = {}
    g_score: dict[Tuple[int, int], float] = {start: 0.0}

    # Possible cardinal moves: Up, Down, Left, Right
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while open_heap:
        current_f, _, current = heapq.heappop(open_heap)

        if current == goal:
            # Reconstruct path
            path = []
            curr = goal
            while curr in came_from:
                path.append(curr)
                curr = came_from[curr]
            path.reverse()
            return path

        current_g = g_score[current]

        for dr, dc in directions:
            nr, nc = current[0] + dr, current[1] + dc
            neighbor = (nr, nc)

            # Check boundaries
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue

            cell_val = grid[nr, nc]

            # Wall or shelf check
            if cell_val == 1:
                continue

            # Dynamic obstacle check
            if avoid_dynamic and cell_val == 4 and neighbor != goal:
                continue

            tentative_g = current_g + 1.0

            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                f_score = tentative_g + manhattan_heuristic(neighbor, goal)
                came_from[neighbor] = current
                counter += 1
                heapq.heappush(open_heap, (f_score, counter, neighbor))

    return []
