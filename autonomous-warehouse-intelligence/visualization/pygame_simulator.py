"""
Real-time Pygame Visualizer for Autonomous Warehouse Intelligence (AWI).
"""

import argparse
import sys
from collections import deque
from pathlib import Path
from typing import Optional, Union

# Ensure autonomous-warehouse-intelligence root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pygame
import numpy as np

from environment.warehouse import (
    WarehouseEnv,
    CELL_EMPTY,
    CELL_WALL,
    CELL_PACKAGE,
    CELL_DELIVERY,
    CELL_DYNAMIC,
)
from environment.fleet_warehouse import MultiAgentWarehouseEnv
from agents.fleet_coordinator import FleetCoordinator
from agents.astar_agent import AStarAgent
from agents.dqn_agent import DDQNAgent
from agents.hybrid_agent import HybridAgent

# Color Palette (Dark Mode Industrial Theme)
COLOR_BG = (24, 26, 32)
COLOR_FLOOR = (35, 39, 47)
COLOR_GRID_LINE = (48, 54, 66)
COLOR_SHELF = (90, 100, 115)
COLOR_PACKAGE = (245, 158, 11)        # Amber / Orange
COLOR_DELIVERY = (16, 185, 129)       # Emerald Green
COLOR_DYNAMIC = (239, 68, 68)         # Coral / Red
COLOR_DYNAMIC_UNPERCEIVED = (130, 40, 40)  # Dimmed Red for obstacles outside FoW
COLOR_ROBOT_SEEK = (59, 130, 246)     # Sky Blue
COLOR_ROBOT_CARRY = (168, 85, 247)    # Purple / Loaded
COLOR_FOW_BOX = (56, 189, 248, 45)    # Translucent Light Cyan
COLOR_FOW_BORDER = (56, 189, 248, 180)
COLOR_PATH = (250, 204, 21)           # Yellow waypoint trail
COLOR_HUD_BG = (18, 20, 24)
COLOR_TEXT_PRIMARY = (243, 244, 246)
COLOR_TEXT_SECONDARY = (156, 163, 175)
COLOR_TEXT_ACCENT = (14, 165, 233)


def run_simulator(
    level: int = 4,
    fps: int = 10,
    seed: Optional[int] = 42,
    episodes: int = 5,
    cell_size: int = 24,
    agent_type: str = "astar",
    checkpoint: Optional[str] = None,
    epsilon: float = 0.05,
) -> None:
    """
    Runs the live Pygame simulator with either AStarAgent or DDQNAgent.
    """
    pygame.init()
    pygame.font.init()

    font_title = pygame.font.SysFont("Segoe UI", 16, bold=True)
    font_body = pygame.font.SysFont("Segoe UI", 13)
    font_badge = pygame.font.SysFont("Segoe UI", 11, bold=True)

    env = WarehouseEnv(level=level)

    agent_union: Union[AStarAgent, DDQNAgent, HybridAgent]
    hybrid_agent_ref: Optional[HybridAgent] = None
    dqn_agent_ref: Optional[DDQNAgent] = None
    astar_agent_ref: Optional[AStarAgent] = None

    if agent_type == "hybrid":
        hybrid_agent_ref = HybridAgent()
        ckpt_file = checkpoint or f"autonomous-warehouse-intelligence/experiments/checkpoints/ddqn_level{level}.pt"
        ckpt_path = Path(ckpt_file)
        if ckpt_path.is_file():
            print(f"Loading Hybrid DDQN weights: {ckpt_path}")
            hybrid_agent_ref.load(ckpt_path)
            hybrid_agent_ref.dqn.epsilon = epsilon
        else:
            print(f"Warning: Checkpoint '{ckpt_file}' not found. Using untrained neural weights for hybrid.")
        agent_union = hybrid_agent_ref
    elif agent_type == "dqn":
        dqn_agent_ref = DDQNAgent()
        ckpt_file = checkpoint or f"autonomous-warehouse-intelligence/experiments/checkpoints/ddqn_level{level}.pt"
        ckpt_path = Path(ckpt_file)
        if ckpt_path.is_file():
            print(f"Loading DDQN checkpoint: {ckpt_path}")
            dqn_agent_ref.load(ckpt_path)
            dqn_agent_ref.epsilon = epsilon
        else:
            print(f"Warning: Checkpoint '{ckpt_file}' not found. Using untrained weights.")
        agent_union = dqn_agent_ref
    else:
        astar_agent_ref = AStarAgent(avoid_dynamic=True)
        agent_union = astar_agent_ref

    grid_size = env.grid_size
    grid_px = grid_size * cell_size
    hud_height = 110
    win_width = max(grid_px, 620)
    win_height = grid_px + hud_height
    grid_offset_x = (win_width - grid_px) // 2

    screen = pygame.display.set_mode((win_width, win_height))
    pygame.display.set_caption(f"AWI Warehouse Simulator — Level {level}")
    clock = pygame.time.Clock()

    cur_seed = seed
    current_episode = 1
    obs, info = env.reset(seed=cur_seed)
    paused = False
    episode_reward = 0.0
    status_msg = "Planning route to package..."

    recent_positions = deque(maxlen=6)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    cur_seed = (cur_seed + 1) if cur_seed is not None else None
                    obs, info = env.reset(seed=cur_seed)
                    episode_reward = 0.0
                    recent_positions.clear()
                    status_msg = "Manual Reset."

        # Agent step if not paused
        if not paused and running:
            if hybrid_agent_ref is not None:
                action = hybrid_agent_ref.select_action(env, obs, training=False)
            elif dqn_agent_ref is not None:
                action = dqn_agent_ref.select_action(obs, training=False)
                # Anti-oscillation guard: detect 2-cell ping-pong (A -> B -> A -> B)
                recent_positions.append(env.robot_pos)
                if len(recent_positions) == 6:
                    if (
                        recent_positions[0] == recent_positions[2] == recent_positions[4]
                        and recent_positions[1] == recent_positions[3] == recent_positions[5]
                    ):
                        q_vals = dqn_agent_ref.get_q_values(obs)
                        sorted_actions = np.argsort(q_vals)[::-1]
                        for alt_action in sorted_actions[1:]:
                            if alt_action not in (action, 4):
                                action = int(alt_action)
                                break
            elif astar_agent_ref is not None:
                action = astar_agent_ref.select_action(env)
            else:
                action = 4
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward

            if env.has_package:
                status_msg = "Package secured! Navigating to delivery..."
            else:
                status_msg = "Seeking package pickup location..."

            if terminated:
                status_msg = f"Delivery Success! Reward: {episode_reward:.1f}"
                if current_episode < episodes:
                    current_episode += 1
                    cur_seed = (cur_seed + 1) if cur_seed is not None else None
                    obs, info = env.reset(seed=cur_seed)
                    episode_reward = 0.0
                else:
                    paused = True
            elif truncated:
                status_msg = "Episode Timed Out!"
                if current_episode < episodes:
                    current_episode += 1
                    cur_seed = (cur_seed + 1) if cur_seed is not None else None
                    obs, info = env.reset(seed=cur_seed)
                    episode_reward = 0.0
                else:
                    paused = True

        # Render Frame
        screen.fill(COLOR_BG)

        # 1. Draw Grid Tiles and Shelves
        for r in range(grid_size):
            for c in range(grid_size):
                x = grid_offset_x + c * cell_size
                y = r * cell_size
                rect = pygame.Rect(x, y, cell_size, cell_size)

                # Floor
                pygame.draw.rect(screen, COLOR_FLOOR, rect)
                pygame.draw.rect(screen, COLOR_GRID_LINE, rect, 1)

                # Shelves / Static obstacles
                if env.static_grid[r, c] == CELL_WALL:
                    shelf_rect = pygame.Rect(x + 2, y + 2, cell_size - 4, cell_size - 4)
                    pygame.draw.rect(screen, COLOR_SHELF, shelf_rect, border_radius=3)

        # 2. Draw Package (if not picked up)
        if not env.has_package:
            pr, pc = env.package_pos
            px = grid_offset_x + pc * cell_size + cell_size // 2
            py = pr * cell_size + cell_size // 2
            pygame.draw.circle(screen, COLOR_PACKAGE, (px, py), max(4, cell_size // 3))
            pkg_badge = font_badge.render("P", True, (0, 0, 0))
            screen.blit(pkg_badge, pkg_badge.get_rect(center=(px, py)))

        # 3. Draw Delivery Station
        dr, dc = env.delivery_pos
        dx = grid_offset_x + dc * cell_size + 2
        dy = dr * cell_size + 2
        d_rect = pygame.Rect(dx, dy, cell_size - 4, cell_size - 4)
        pygame.draw.rect(screen, COLOR_DELIVERY, d_rect, border_radius=4)
        del_badge = font_badge.render("D", True, (0, 0, 0))
        screen.blit(del_badge, del_badge.get_rect(center=d_rect.center))

        # 4. Draw Planned A* Path Trail (if available)
        if hasattr(agent_union, "last_path") and agent_union.last_path:
            for step_r, step_c in agent_union.last_path:
                cx = grid_offset_x + step_c * cell_size + cell_size // 2
                cy = step_r * cell_size + cell_size // 2
                pygame.draw.circle(screen, COLOR_PATH, (cx, cy), max(2, cell_size // 6))

        # 5. Draw Dynamic Obstacles (Distinct styling for perceived vs unperceived)
        rr, rc = env.robot_pos
        for dyn in env.dynamic_obstacles:
            orow, ocol = dyn.pos
            ox = grid_offset_x + ocol * cell_size + cell_size // 2
            oy = orow * cell_size + cell_size // 2
            in_fow = abs(orow - rr) <= 3 and abs(ocol - rc) <= 3
            dyn_color = COLOR_DYNAMIC if in_fow else COLOR_DYNAMIC_UNPERCEIVED
            pygame.draw.circle(screen, dyn_color, (ox, oy), max(4, cell_size // 3))
            # Directional heading indicator
            hr, hc = dyn.heading
            pygame.draw.line(
                screen,
                (255, 255, 255),
                (ox, oy),
                (ox + hc * (cell_size // 3), oy + hr * (cell_size // 3)),
                2,
            )

        # 6. Draw 7x7 Fog-of-War Sensor Cone (Center at robot)
        fow_min_c = max(0, rc - 3)
        fow_max_c = min(grid_size - 1, rc + 3)
        fow_min_r = max(0, rr - 3)
        fow_max_r = min(grid_size - 1, rr + 3)

        fow_left = grid_offset_x + fow_min_c * cell_size
        fow_top = fow_min_r * cell_size
        fow_w = (fow_max_c - fow_min_c + 1) * cell_size
        fow_h = (fow_max_r - fow_min_r + 1) * cell_size

        fow_surface = pygame.Surface((fow_w, fow_h), pygame.SRCALPHA)
        fow_surface.fill(COLOR_FOW_BOX)
        pygame.draw.rect(fow_surface, COLOR_FOW_BORDER, (0, 0, fow_w, fow_h), 2)
        screen.blit(fow_surface, (fow_left, fow_top))

        # 7. Draw Robot (with payload badge)
        rx = grid_offset_x + rc * cell_size + 2
        ry = rr * cell_size + 2
        r_color = COLOR_ROBOT_CARRY if env.has_package else COLOR_ROBOT_SEEK
        r_rect = pygame.Rect(rx, ry, cell_size - 4, cell_size - 4)
        pygame.draw.rect(screen, r_color, r_rect, border_radius=5)
        robot_tag = font_badge.render("ROB" if not env.has_package else "PKG", True, (255, 255, 255))
        screen.blit(robot_tag, robot_tag.get_rect(center=r_rect.center))

        # 8. Bottom HUD
        hud_rect = pygame.Rect(0, grid_px, win_width, hud_height)
        pygame.draw.rect(screen, COLOR_HUD_BG, hud_rect)
        pygame.draw.line(screen, COLOR_GRID_LINE, (0, grid_px), (win_width, grid_px), 2)

        # Line 1: Title and Status
        mode_str = f" [{agent_union.last_mode}]" if hasattr(agent_union, "last_mode") else ""
        t_title = font_title.render(f"AWI Autonomous Warehouse Navigation{mode_str}", True, COLOR_TEXT_PRIMARY)
        t_state = font_body.render(f"Status: {status_msg}", True, COLOR_TEXT_ACCENT)
        screen.blit(t_title, (16, grid_px + 8))
        screen.blit(t_state, (16, grid_px + 32))

        # Line 2: Telemetry
        telemetry = (
            f"Episode: {current_episode}/{episodes}  |  "
            f"Step: {env.step_count}/{env.max_steps}  |  "
            f"Reward: {episode_reward:+.1f}  |  "
            f"Collisions: {env.collisions}  |  "
            f"Has Package: {env.has_package}"
        )
        t_telem = font_body.render(telemetry, True, COLOR_TEXT_SECONDARY)
        screen.blit(t_telem, (16, grid_px + 56))

        # Line 3: Interactive Controls
        controls = "Controls: [SPACE] Pause/Resume  |  [R] Reset  |  [Q/ESC] Quit"
        t_ctrl = font_badge.render(controls, True, COLOR_TEXT_SECONDARY)
        screen.blit(t_ctrl, (16, grid_px + 82))

        pygame.display.flip()
        clock.tick(fps)

    pygame.quit()


def run_fleet_simulator(
    num_robots: int = 3,
    level: int = 4,
    fps: int = 10,
    seed: Optional[int] = 42,
    cell_size: int = 24,
) -> None:
    """
    Runs multi-AMR warehouse simulation with space-time deconfliction and priority booking.
    """
    pygame.init()
    pygame.font.init()

    font_title = pygame.font.SysFont("Segoe UI", 16, bold=True)
    font_body = pygame.font.SysFont("Segoe UI", 13)
    font_badge = pygame.font.SysFont("Segoe UI", 11, bold=True)

    env = MultiAgentWarehouseEnv(num_robots=num_robots, level=level)
    coordinator = FleetCoordinator(num_robots=num_robots)

    grid_size = env.grid_size
    grid_px = grid_size * cell_size
    hud_height = 110
    win_width = max(grid_px, 620)
    win_height = grid_px + hud_height
    grid_offset_x = (win_width - grid_px) // 2

    screen = pygame.display.set_mode((win_width, win_height))
    pygame.display.set_caption(f"AWI Multi-AMR Fleet Command — {num_robots} AMRs")
    clock = pygame.time.Clock()

    obs, _ = env.reset(seed=seed)
    coordinator.plan_fleet(env)

    robot_colors = [
        (0, 212, 255),    # Cyan
        (168, 85, 247),   # Violet
        (16, 185, 129),   # Emerald
        (250, 204, 21),   # Yellow
        (244, 63, 94),    # Rose
    ]

    paused = False
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    obs, _ = env.reset(seed=seed)
                    coordinator.plan_fleet(env)

        if not paused:
            actions = coordinator.select_actions(env, obs)
            obs, rewards, term, trunc, info = env.step(actions)
            if all(trunc.values()):
                paused = True

        screen.fill(COLOR_BG)

        # 1. Draw Grid Tiles and Shelves
        for r in range(grid_size):
            for c in range(grid_size):
                x = grid_offset_x + c * cell_size
                y = r * cell_size
                rect = pygame.Rect(x, y, cell_size, cell_size)
                pygame.draw.rect(screen, COLOR_FLOOR, rect)
                pygame.draw.rect(screen, COLOR_GRID_LINE, rect, 1)
                if env.static_grid[r, c] == CELL_WALL:
                    shelf_rect = pygame.Rect(x + 2, y + 2, cell_size - 4, cell_size - 4)
                    pygame.draw.rect(screen, COLOR_SHELF, shelf_rect, border_radius=3)

        # 2. Draw Fleet Waypoint Paths, Packages, Deliveries, and Robots
        for r_idx, rob in enumerate(env.robots):
            c_rgb = robot_colors[r_idx % len(robot_colors)]

            # Waypoints path
            if r_idx in coordinator.robot_paths and coordinator.robot_paths[r_idx]:
                for step_r, step_c in coordinator.robot_paths[r_idx]:
                    cx = grid_offset_x + step_c * cell_size + cell_size // 2
                    cy = step_r * cell_size + cell_size // 2
                    pygame.draw.circle(screen, c_rgb, (cx, cy), max(2, cell_size // 7))

            # Package
            if not rob.has_package and rob.assigned_pkg_id is not None:
                pkg = next((t for t in env.tasks if t.task_id == rob.assigned_pkg_id), None)
                if pkg is not None:
                    pr, pc = pkg.pickup_pos
                    px = grid_offset_x + pc * cell_size + cell_size // 2
                    py = pr * cell_size + cell_size // 2
                    pygame.draw.circle(screen, c_rgb, (px, py), max(4, cell_size // 3))
                    p_badge = font_badge.render(f"P{r_idx}", True, (0, 0, 0))
                    screen.blit(p_badge, p_badge.get_rect(center=(px, py)))

            # Delivery
            dr, dc = rob.delivery_pos
            dx = grid_offset_x + dc * cell_size + 2
            dy = dr * cell_size + 2
            d_rect = pygame.Rect(dx, dy, cell_size - 4, cell_size - 4)
            pygame.draw.rect(screen, c_rgb, d_rect, border_radius=4)
            d_badge = font_badge.render(f"D{r_idx}", True, (0, 0, 0))
            screen.blit(d_badge, d_badge.get_rect(center=d_rect.center))

            # Robot
            rr, rc = rob.pos
            rx = grid_offset_x + rc * cell_size + cell_size // 2
            ry = rr * cell_size + cell_size // 2
            pygame.draw.circle(screen, c_rgb, (rx, ry), max(5, cell_size // 2 - 2))
            tag = f"R{r_idx}"
            r_badge = font_badge.render(tag, True, (0, 0, 0))
            screen.blit(r_badge, r_badge.get_rect(center=(rx, ry)))

        # 3. Dynamic Obstacles
        for dyn in env.dynamic_obstacles:
            orow, ocol = dyn.pos
            ox = grid_offset_x + ocol * cell_size + cell_size // 2
            oy = orow * cell_size + cell_size // 2
            pygame.draw.circle(screen, COLOR_DYNAMIC, (ox, oy), max(4, cell_size // 3))

        # 4. HUD
        hud_rect = pygame.Rect(0, grid_px, win_width, hud_height)
        pygame.draw.rect(screen, COLOR_HUD_BG, hud_rect)
        pygame.draw.line(screen, COLOR_GRID_LINE, (0, grid_px), (win_width, grid_px), 2)

        t_title = font_title.render(f"AWI Multi-AMR Fleet ({num_robots} Coordinated Robots)", True, COLOR_TEXT_PRIMARY)
        screen.blit(t_title, (16, grid_px + 8))

        stats = f"Step: {env.step_count}/{env.max_steps} | Deliveries: {env.total_fleet_deliveries} | Inter-AMR Collisions: {env.total_inter_robot_collisions}"
        t_stats = font_body.render(stats, True, COLOR_TEXT_ACCENT)
        screen.blit(t_stats, (16, grid_px + 36))

        controls = "Controls: [SPACE] Pause/Resume  |  [R] Reset  |  [Q/ESC] Quit"
        t_ctrl = font_badge.render(controls, True, COLOR_TEXT_SECONDARY)
        screen.blit(t_ctrl, (16, grid_px + 74))

        pygame.display.flip()
        clock.tick(fps)

    pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="AWI Pygame Warehouse Simulator")
    parser.add_argument("--level", type=int, default=4, choices=[1, 2, 3, 4, 5], help="Curriculum level (1-5)")
    parser.add_argument("--agent", type=str, default="astar", choices=["astar", "dqn", "hybrid"], help="Agent type: 'astar', 'dqn', or 'hybrid'")
    parser.add_argument("--fleet", type=int, default=0, help="Number of synchronized AMRs to run in fleet mode (e.g. 3 or 4)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model weights checkpoint")
    parser.add_argument("--epsilon", type=float, default=0.05, help="Epsilon exploration rate for DDQN agent")
    parser.add_argument("--fps", type=int, default=10, help="Frames per second")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for environment reset (omit for random seed)")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to simulate")
    parser.add_argument("--cell-size", type=int, default=24, help="Grid tile pixel dimension")
    args = parser.parse_args()

    if args.fleet > 0:
        run_fleet_simulator(
            num_robots=args.fleet,
            level=args.level,
            fps=args.fps,
            seed=args.seed or 42,
            cell_size=args.cell_size,
        )
    else:
        run_simulator(
            level=args.level,
            fps=args.fps,
            seed=args.seed,
            episodes=args.episodes,
            cell_size=args.cell_size,
            agent_type=args.agent,
            checkpoint=args.checkpoint,
            epsilon=args.epsilon,
        )


if __name__ == "__main__":
    main()
