"""
Autonomous Warehouse Intelligence (AWI) — Interactive Streamlit Explainability Studio.
Features a seed-locked 3-agent live arena, automated hands-free simulation loop,
crisp cyber-industrial grid rendering, and explainable neural advantage (Delta Q) metrics.
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from environment.warehouse import (
    WarehouseEnv,
    CELL_EMPTY,
    CELL_WALL,
    CELL_PACKAGE,
    CELL_DELIVERY,
    CELL_DYNAMIC,
)
from agents.astar_agent import AStarAgent
from agents.dqn_agent import DDQNAgent
from agents.hybrid_agent import HybridAgent
from environment.fleet_warehouse import MultiAgentWarehouseEnv
from agents.fleet_coordinator import FleetCoordinator
from planning.astar import astar_search
from training.config import CHECKPOINT_DIR, PLOT_DIR

# Page configuration
st.set_page_config(
    page_title="AWI — Autonomous Warehouse Intelligence Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Cyber-industrial dark theme with strict palette:
# Cyber Slate (#0b0f17, #162032), Electric Cyan (#00d4ff), Emerald (#10b981), Violet (#a855f7), Crimson (#f43f5e)
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0f17;
        color: #e2e8f0;
    }
    .metric-card {
        background: linear-gradient(135deg, #131b2b 0%, #1a253a 100%);
        border: 1px solid #293852;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
    .badge-astar {
        background: linear-gradient(90deg, #0284c7 0%, #00d4ff 100%);
        color: #0b0f17;
        padding: 3px 10px;
        border-radius: 12px;
        font-weight: 700;
        font-size: 11px;
        letter-spacing: 0.5px;
    }
    .badge-hazard {
        background: linear-gradient(90deg, #e11d48 0%, #f43f5e 100%);
        color: #ffffff;
        padding: 3px 10px;
        border-radius: 12px;
        font-weight: 700;
        font-size: 11px;
        letter-spacing: 0.5px;
        animation: pulse 1.5s infinite;
    }
    .timeline-pill {
        display: inline-block;
        width: 6px;
        height: 14px;
        border-radius: 2px;
        margin-right: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_agents(level: int) -> Tuple[AStarAgent, DDQNAgent, HybridAgent]:
    """Loads agents with checkpoint caching."""
    astar = AStarAgent(avoid_dynamic=True)

    dqn = DDQNAgent()
    dqn.epsilon = 0.05
    ckpt_candidates = [
        CHECKPOINT_DIR / f"ddqn_level{level}.pt",
        CHECKPOINT_DIR / "ddqn_level4.pt",
        CHECKPOINT_DIR / "ddqn_level2.pt",
    ]
    for ckpt in ckpt_candidates:
        if ckpt.is_file():
            dqn.load(ckpt)
            dqn.epsilon = 0.05
            break

    hybrid = HybridAgent()
    for ckpt in ckpt_candidates:
        if ckpt.is_file():
            hybrid.load(ckpt)
            hybrid.dqn.epsilon = 0.05
            break

    return astar, dqn, hybrid


@st.cache_data
def load_benchmark_data() -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Loads benchmark summary and raw episodes CSVs."""
    results_dir = BASE_DIR / "experiments" / "results"
    summary_path = results_dir / "benchmark_summary.csv"
    raw_path = results_dir / "raw_episodes.csv"

    df_summary = pd.read_csv(summary_path) if summary_path.is_file() else None
    df_raw = pd.read_csv(raw_path) if raw_path.is_file() else None
    return df_summary, df_raw


def init_arena_state(level: int, seed: int):
    """Initializes synchronized 3-agent arena environment state."""
    env_astar = WarehouseEnv(level=level, max_steps=250)
    obs_astar, _ = env_astar.reset(seed=seed)

    env_dqn = WarehouseEnv(level=level, max_steps=250)
    obs_dqn, _ = env_dqn.reset(seed=seed)

    env_hybrid = WarehouseEnv(level=level, max_steps=250)
    obs_hybrid, _ = env_hybrid.reset(seed=seed)

    # Calculate optimal baseline A* path steps for efficiency comparison
    full_grid = env_astar.static_grid.copy()
    full_grid[env_astar.delivery_pos] = 0
    full_grid[env_astar.package_pos] = 0
    path_to_pkg = astar_search(full_grid, env_astar.robot_pos, env_astar.package_pos, avoid_dynamic=False)
    path_to_del = astar_search(full_grid, env_astar.package_pos, env_astar.delivery_pos, avoid_dynamic=False)
    optimal_steps = max(1, len(path_to_pkg) + len(path_to_del))

    st.session_state.arena = {
        "level": level,
        "seed": seed,
        "envs": {"A*": env_astar, "Double DQN": env_dqn, "Hybrid A*+DDQN": env_hybrid},
        "observations": {"A*": obs_astar, "Double DQN": obs_dqn, "Hybrid A*+DDQN": obs_hybrid},
        "histories": {
            "A*": {"rewards": 0.0, "done": False, "trajectory": [env_astar.robot_pos]},
            "Double DQN": {"rewards": 0.0, "done": False, "trajectory": [env_dqn.robot_pos]},
            "Hybrid A*+DDQN": {"rewards": 0.0, "done": False, "trajectory": [env_hybrid.robot_pos]},
        },
        "step_count": 0,
        "optimal_steps": optimal_steps,
    }


def step_arena(astar_agent: AStarAgent, dqn_agent: DDQNAgent, hybrid_agent: HybridAgent) -> bool:
    """Executes one step across all 3 synchronized environments. Returns True if all finished."""
    arena = st.session_state.arena
    arena["step_count"] += 1

    agents_map = {
        "A*": (astar_agent, lambda ag, env, obs: ag.select_action(env)),
        "Double DQN": (dqn_agent, lambda ag, env, obs: ag.select_action(obs, training=False)),
        "Hybrid A*+DDQN": (hybrid_agent, lambda ag, env, obs: ag.select_action(env, obs, training=False)),
    }

    all_done = True
    for name, (agent, act_fn) in agents_map.items():
        hist = arena["histories"][name]
        env = arena["envs"][name]
        obs = arena["observations"][name]

        if not hist["done"]:
            action = act_fn(agent, env, obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            hist["rewards"] += reward
            hist["trajectory"].append(env.robot_pos)
            arena["observations"][name] = next_obs
            if terminated or truncated:
                hist["done"] = True

        if not hist["done"]:
            all_done = False

    return all_done


def render_warehouse_grid(env: WarehouseEnv, trajectory: List[Tuple[int, int]], agent_name: str) -> go.Figure:
    """
    Renders a high-contrast cyber-industrial grid matching WarehouseEnv & Pygame coordinate systems:
    - Floor corridors: deep slate-blue (#162032) with clean gridlines.
    - Shelves: beveled solid slate (#475569) with (#64748b) borders.
    - Shaded 7x7 Fog-of-War sensor zone (#00d4ff).
    - Sleek movement breadcrumb trajectory trails.
    - Coordinates strictly adhere to: row 0 at the top, column 0 at the left.
    """
    grid_size = env.grid_size
    fig = go.Figure()

    # 1. Base grid floor heatmap (sharp contrast between floor and walls)
    # Note: static_grid has shape (grid_size, grid_size) where static_grid[r, c] is cell at row r, col c.
    grid_display = np.where(env.static_grid == CELL_WALL, 1.0, 0.0)

    fig.add_trace(
        go.Heatmap(
            z=grid_display,
            x=list(range(grid_size)),
            y=list(range(grid_size)),
            colorscale=[
                [0.0, "#162032"],      # Traversable floor corridor
                [0.5, "#162032"],
                [0.5001, "#475569"],  # Solid shelf wall
                [1.0, "#475569"],
            ],
            showscale=False,
            hoverinfo="none",
            xgap=1.5,
            ygap=1.5,
        )
    )

    # 2. Package (if not picked up): Bright yellow beacon
    if not env.has_package:
        pr, pc = env.package_pos
        fig.add_trace(
            go.Scatter(
                x=[pc],
                y=[pr],
                mode="markers+text",
                text=["PKG"],
                textposition="middle center",
                textfont=dict(color="#0b0f17", size=9, family="Segoe UI"),
                marker=dict(symbol="diamond", size=18, color="#facc15", line=dict(width=1.5, color="#fef08a")),
                name="Package",
            )
        )

    # 3. Delivery Station: Glowing emerald pad
    dr, dc = env.delivery_pos
    fig.add_trace(
        go.Scatter(
            x=[dc],
            y=[dr],
            mode="markers+text",
            text=["DEL"],
            textposition="middle center",
            textfont=dict(color="#ffffff", size=9, family="Segoe UI"),
            marker=dict(symbol="square", size=18, color="#10b981", line=dict(width=1.5, color="#6ee7b7")),
            name="Delivery",
        )
    )

    # 4. Dynamic Moving Workers: High-contrast crimson circles with white outlines
    rr, rc = env.robot_pos
    for dyn in env.dynamic_obstacles:
        d_r, d_c = dyn.pos
        in_fow = abs(d_r - rr) <= 3 and abs(d_c - rc) <= 3
        dyn_color = "#f43f5e" if in_fow else "#881337"
        dyn_line = "#ffffff" if in_fow else "#4c0519"
        fig.add_trace(
            go.Scatter(
                x=[d_c],
                y=[d_r],
                mode="markers",
                marker=dict(symbol="circle", size=14, color=dyn_color, line=dict(width=1.5, color=dyn_line)),
                name="Worker (Visible)" if in_fow else "Worker (FoW Masked)",
                hovertext=f"Worker @ ({d_r}, {d_c})",
            )
        )

    # 5. Trajectory Breadcrumb Trail
    if len(trajectory) > 1:
        traj_r, traj_c = zip(*trajectory)
        fig.add_trace(
            go.Scatter(
                x=traj_c,
                y=traj_r,
                mode="lines",
                line=dict(color="#00d4ff", width=2.5, dash="dot"),
                hoverinfo="none",
                name="Path Trail",
            )
        )

    # 6. AMR Robot (Electric cyan when seeking, vivid violet when carrying package)
    robot_color = "#a855f7" if env.has_package else "#00d4ff"
    robot_tag = "AMR-P" if env.has_package else "AMR"
    fig.add_trace(
        go.Scatter(
            x=[rc],
            y=[rr],
            mode="markers+text",
            text=[robot_tag],
            textposition="middle center",
            textfont=dict(color="#ffffff" if env.has_package else "#0b0f17", size=9, family="Segoe UI"),
            marker=dict(symbol="circle", size=22, color=robot_color, line=dict(width=2, color="#ffffff")),
            name="Robot",
        )
    )

    # 7. Shaded 7x7 Fog-of-War Sensor Cone with dashed electric-cyan outline
    min_c, max_c = max(0, rc - 3), min(grid_size - 1, rc + 3)
    min_r, max_r = max(0, rr - 3), min(grid_size - 1, rr + 3)
    fig.add_shape(
        type="rect",
        x0=min_c - 0.5,
        y0=min_r - 0.5,
        x1=max_c + 0.5,
        y1=max_r + 0.5,
        line=dict(color="#00d4ff", width=1.8, dash="dash"),
        fillcolor="rgba(0, 212, 255, 0.12)",
    )

    fig.update_layout(
        title=dict(text=agent_name, font=dict(size=14, color="#e2e8f0", family="Segoe UI")),
        xaxis=dict(range=[-0.5, grid_size - 0.5], showgrid=False, zeroline=False, visible=False),
        yaxis=dict(autorange="reversed", showgrid=False, zeroline=False, visible=False, scaleanchor="x"),
        plot_bgcolor="#0b0f17",
        paper_bgcolor="#0b0f17",
        margin=dict(l=6, r=6, t=28, b=6),
        showlegend=False,
        height=330,
    )
    return fig


def render_fleet_grid(env: MultiAgentWarehouseEnv, paths: Dict[int, List[Tuple[int, int]]]) -> go.Figure:
    """
    Renders multi-AMR warehouse fleet with distinct color-coded robots and paths:
    Robot 0: Electric Cyan (#00d4ff)
    Robot 1: Vivid Violet (#a855f7)
    Robot 2: Radiant Emerald (#10b981)
    Robot 3: Amber Gold (#facc15)
    Robot 4: Bright Rose (#f43f5e)
    """
    grid_size = env.grid_size
    fig = go.Figure()

    robot_colors = ["#00d4ff", "#a855f7", "#10b981", "#facc15", "#f43f5e"]

    # 1. Base grid floor heatmap
    grid_display = np.where(env.static_grid == CELL_WALL, 1.0, 0.0)
    fig.add_trace(
        go.Heatmap(
            z=grid_display,
            x=list(range(grid_size)),
            y=list(range(grid_size)),
            colorscale=[
                [0.0, "#162032"],
                [0.5, "#162032"],
                [0.5001, "#475569"],
                [1.0, "#475569"],
            ],
            showscale=False,
            hoverinfo="none",
            xgap=1.5,
            ygap=1.5,
        )
    )

    # 2. Render each robot's path, package, delivery station, and robot marker
    for r_idx, rob in enumerate(env.robots):
        color = robot_colors[r_idx % len(robot_colors)]

        # Path Trail
        if r_idx in paths and paths[r_idx]:
            p_r, p_c = zip(*paths[r_idx])
            fig.add_trace(
                go.Scatter(
                    x=p_c,
                    y=p_r,
                    mode="lines",
                    line=dict(color=color, width=2, dash="dot"),
                    hoverinfo="none",
                    name=f"Path AMR-{r_idx}",
                )
            )

        # Package (if not picked up)
        if not rob.has_package and rob.assigned_pkg_id is not None:
            pkg = next((t for t in env.tasks if t.task_id == rob.assigned_pkg_id), None)
            if pkg is not None:
                pr, pc = pkg.pickup_pos
                fig.add_trace(
                    go.Scatter(
                        x=[pc],
                        y=[pr],
                        mode="markers+text",
                        text=[f"P{r_idx}"],
                        textposition="middle center",
                        textfont=dict(color="#0b0f17", size=8, family="Segoe UI"),
                        marker=dict(symbol="diamond", size=16, color=color, line=dict(width=1.5, color="#ffffff")),
                        name=f"PKG-{r_idx}",
                    )
                )

        # Delivery Station
        dr, dc = rob.delivery_pos
        fig.add_trace(
            go.Scatter(
                x=[dc],
                y=[dr],
                mode="markers+text",
                text=[f"D{r_idx}"],
                textposition="middle center",
                textfont=dict(color="#ffffff", size=8, family="Segoe UI"),
                marker=dict(symbol="square", size=16, color=color, line=dict(width=1.5, color="#ffffff")),
                name=f"DEL-{r_idx}",
            )
        )

        # AMR Robot marker
        rr, rc = rob.pos
        tag = f"R{r_idx}-P" if rob.has_package else f"R{r_idx}"
        fig.add_trace(
            go.Scatter(
                x=[rc],
                y=[rr],
                mode="markers+text",
                text=[tag],
                textposition="middle center",
                textfont=dict(color="#0b0f17" if not rob.has_package else "#ffffff", size=9, family="Segoe UI"),
                marker=dict(symbol="circle", size=22, color=color, line=dict(width=2, color="#ffffff")),
                name=f"AMR-{r_idx}",
            )
        )

    # 3. Dynamic Moving Workers
    for dyn in env.dynamic_obstacles:
        d_r, d_c = dyn.pos
        fig.add_trace(
            go.Scatter(
                x=[d_c],
                y=[d_r],
                mode="markers",
                marker=dict(symbol="circle", size=13, color="#ef4444", line=dict(width=1.5, color="#ffffff")),
                name="Worker",
                hovertext=f"Worker @ ({d_r}, {d_c})",
            )
        )

    fig.update_layout(
        title=dict(text=f"Multi-AMR Fleet Operations ({len(env.robots)} Synchronized Robots)", font=dict(size=14, color="#e2e8f0", family="Segoe UI")),
        xaxis=dict(range=[-0.5, grid_size - 0.5], showgrid=False, zeroline=False, visible=False),
        yaxis=dict(range=[-0.5, grid_size - 0.5], autorange="reversed", showgrid=False, zeroline=False, visible=False, scaleanchor="x"),
        plot_bgcolor="#0b0f17",
        paper_bgcolor="#0b0f17",
        margin=dict(l=6, r=6, t=28, b=6),
        showlegend=False,
        height=540,
    )
    return fig


def render_q_values_chart(q_values: np.ndarray) -> go.Figure:
    """
    Renders Relative Advantage Q-Value Bars (Delta Q).
    Normalizes width using relative advantage: adv = q - min(q).
    Displays raw Q-value alongside advantage delta for instant explainability.
    """
    actions = ["WAIT (4)", "RIGHT (3)", "LEFT (2)", "DOWN (1)", "UP (0)"]
    raw_vals = [q_values[4], q_values[3], q_values[2], q_values[1], q_values[0]]
    min_q = np.min(q_values)
    max_q = np.max(q_values)
    range_q = max_q - min_q + 1e-5

    # Compute normalized bar width with 0.12 visual floor
    norm_widths = [0.12 + 0.88 * ((v - min_q) / range_q) for v in raw_vals]
    labels = [
        f"{v:+.1f} (Δ+{v - min_q:.1f})" if v != max_q else f"★ {v:+.1f} (BEST)"
        for v in raw_vals
    ]
    colors = ["#10b981" if v == max_q else "#263244" for v in raw_vals]

    fig = go.Figure(
        go.Bar(
            x=norm_widths,
            y=actions,
            orientation="h",
            marker=dict(color=colors, line=dict(width=1, color="#37475d")),
            text=labels,
            textposition="auto",
            textfont=dict(size=10, color="#f1f5f9"),
        )
    )
    fig.update_layout(
        title=dict(text="Relative Action Advantage (ΔQ)", font=dict(size=11, color="#94a3b8")),
        plot_bgcolor="#111827",
        paper_bgcolor="#111827",
        xaxis=dict(showgrid=False, zeroline=False, visible=False, range=[0, 1.15]),
        yaxis=dict(tickfont=dict(color="#cbd5e1", size=10)),
        margin=dict(l=8, r=8, t=24, b=8),
        height=135,
    )
    return fig


def render_arbitration_strip(mode_history: List[str]) -> str:
    """Renders a compact horizontal timeline strip for arbitration visualization."""
    if not mode_history:
        return "<span style='font-size:11px; color:#64748b;'>No timeline steps yet</span>"

    recent = mode_history[-35:]  # last 35 steps
    pills = []
    for mode in recent:
        color = "#e11d48" if mode == "DDQN_HAZARD" else "#00d4ff"
        title = "DDQN Hazard Override" if mode == "DDQN_HAZARD" else "A* Global Route"
        pills.append(f"<span class='timeline-pill' style='background:{color};' title='{title}'></span>")
    return "".join(pills)


# ---------------------------------------------------------
# Sidebar Controls & Hands-Free Autoplay
# ---------------------------------------------------------
with st.sidebar:
    st.title("🤖 AWI Studio")
    st.caption("Autonomous Warehouse Intelligence — Explainable Multi-Agent Studio")

    st.markdown("---")

    # Scenario Presets
    scenario_presets = {
        "Preset 1: Dynamic Aisle Conflict (L4)": (4, 42),
        "Preset 2: High-Traffic Congestion (L5)": (5, 100),
        "Preset 3: Stochastic Slip Corridor (L3)": (3, 2026),
        "Custom Configuration": (None, None),
    }

    selected_preset = st.selectbox("Scenario Preset", list(scenario_presets.keys()), index=0)
    preset_level, preset_seed = scenario_presets[selected_preset]

    if preset_level is not None:
        selected_level = preset_level
        selected_seed = preset_seed
        st.info(f"Loaded {selected_preset} (Level {selected_level}, Seed {selected_seed})")
    else:
        selected_level = st.selectbox("Curriculum Level", options=[1, 2, 3, 4, 5], index=3)
        selected_seed = st.number_input("RNG Environment Seed", min_value=1, max_value=999999, value=42, step=1)

    astar_agent, dqn_agent, hybrid_agent = get_agents(selected_level)

    # Autoplay State
    if "is_playing" not in st.session_state:
        st.session_state.is_playing = False

    fps = st.slider("Playback Speed (Steps/Sec)", min_value=1, max_value=15, value=6)

    # Control Buttons
    c_btn1, c_btn2 = st.columns(2)
    with c_btn1:
        if st.session_state.is_playing:
            if st.button("⏸ Pause Simulation", use_container_width=True):
                st.session_state.is_playing = False
                st.rerun()
        else:
            if st.button("▶ Auto-Play Live", use_container_width=True):
                st.session_state.is_playing = True
                st.rerun()

    with c_btn2:
        if st.button("⏭ Step (+1)", use_container_width=True):
            st.session_state.is_playing = False
            if "arena" not in st.session_state or st.session_state.arena["seed"] != selected_seed or st.session_state.arena["level"] != selected_level:
                init_arena_state(selected_level, int(selected_seed))
                hybrid_agent.reset_telemetry()
            step_arena(astar_agent, dqn_agent, hybrid_agent)
            st.rerun()

    if st.button("🔄 Reset Seed Arena", use_container_width=True):
        st.session_state.is_playing = False
        init_arena_state(selected_level, int(selected_seed))
        hybrid_agent.reset_telemetry()
        st.rerun()

    st.markdown("---")
    st.markdown(
        """
        **System Specs**
        - Hardware: NVIDIA RTX 3050 CUDA
        - Sensor: 7x7 Fog-of-War Partial Observability
        - Dynamic Obstacles: 4 Directional AMRs
        - Physics: 5% Stochastic Wheel Slip
        """
    )


# Ensure arena initialized
if (
    "arena" not in st.session_state
    or st.session_state.arena["seed"] != selected_seed
    or st.session_state.arena["level"] != selected_level
):
    init_arena_state(selected_level, int(selected_seed))
    hybrid_agent.reset_telemetry()

arena = st.session_state.arena


# ---------------------------------------------------------
# Main Application Tabs
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "⚔️ Seed-Locked 3-Agent Arena",
    "🚚 Multi-AMR Fleet Operations",
    "📊 Benchmark & Convergence Explorer",
    "📐 System Architecture & Technical MDP",
])

# =========================================================
# TAB 1: 3-Agent Seed-Locked Arena
# =========================================================
with tab1:
    st.markdown(f"### Seed-Locked Execution Arena (Level {selected_level} | Seed: {selected_seed})")
    st.caption("Synchronous multi-agent evaluation under identical warehouse layout, shelf geometries, and dynamic AMR traffic.")

    cols = st.columns(3)
    agent_keys = ["A*", "Double DQN", "Hybrid A*+DDQN"]

    for idx, name in enumerate(agent_keys):
        with cols[idx]:
            env = arena["envs"][name]
            obs = arena["observations"][name]
            hist = arena["histories"][name]

            # Path efficiency calculation
            opt_steps = arena.get("optimal_steps", 25)
            eff_pct = min(100.0, (opt_steps / max(1, env.step_count)) * 100.0) if env.step_count > 0 else 100.0

            # Status indicator
            if env.has_package and env.robot_pos == env.delivery_pos:
                status_tag = "DELIVERED 🎉"
                status_color = "#10b981"
            elif env.has_package:
                status_tag = "CARRYING PKG"
                status_color = "#a855f7"
            else:
                status_tag = "SEEKING PKG"
                status_color = "#00d4ff"

            # Top KPI Header Card
            st.markdown(
                f"""
                <div class="metric-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-weight:700; font-size:14px; color:#f8fafc;">{name}</span>
                        <span style="color:{status_color}; font-weight:700; font-size:11px;">{status_tag}</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; margin-top:6px; font-size:11px; color:#94a3b8;">
                        <span>Steps: <b style="color:#f8fafc;">{env.step_count}</b></span>
                        <span>Collisions: <b style="color:#f43f5e;">{env.collisions}</b></span>
                        <span>Return: <b style="color:#10b981;">{hist['rewards']:+.1f}</b></span>
                        <span>Efficiency: <b style="color:#00d4ff;">{eff_pct:.0f}%</b></span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # High-Contrast Warehouse Grid Plot
            fig_grid = render_warehouse_grid(env, hist["trajectory"], name)
            st.plotly_chart(fig_grid, use_container_width=True, config={"displayModeBar": False}, key=f"grid_{name}_{idx}")

            # Explainable AI Telemetry Cards
            if name == "Hybrid A*+DDQN":
                mode = getattr(hybrid_agent, "last_mode", "ASTAR")
                is_hazard = mode == "DDQN_HAZARD"
                badge_class = "badge-hazard" if is_hazard else "badge-astar"
                mode_label = "DDQN_HAZARD — EVADING WORKER" if is_hazard else "ASTAR — GLOBAL ROUTE"

                st.markdown(
                    f"""
                    <div style="padding:6px 10px; background:#111827; border-radius:6px; border:1px solid #283548; margin-bottom:6px; display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-size:11px; color:#94a3b8;">Arbitration Controller:</span>
                        <span class="{badge_class}">{mode_label}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Timeline Strip
                timeline_html = render_arbitration_strip(hybrid_agent.mode_history)
                st.markdown(
                    f"""
                    <div style="padding:6px 10px; background:#111827; border-radius:6px; border:1px solid #283548; margin-bottom:6px;">
                        <div style="display:flex; justify-content:space-between; font-size:10px; color:#94a3b8; margin-bottom:4px;">
                            <span>Arbitration Timeline (Cyan=A*, Magenta=Hazard):</span>
                            <span><b>{hybrid_agent.hazard_overrides}</b> Overrides</span>
                        </div>
                        <div>{timeline_html}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                q_vals = hybrid_agent.dqn.get_q_values(obs)
                fig_q = render_q_values_chart(q_vals)
                st.plotly_chart(fig_q, use_container_width=True, config={"displayModeBar": False}, key="q_vals_hybrid")

            elif name == "Double DQN":
                st.markdown(
                    """
                    <div style="padding:6px 10px; background:#111827; border-radius:6px; border:1px solid #283548; margin-bottom:6px; display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-size:11px; color:#94a3b8;">Policy Architecture:</span>
                        <span style="color:#00d4ff; font-size:11px; font-weight:600;">Feedforward LayerNorm DDQN</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                q_vals = dqn_agent.get_q_values(obs)
                fig_q = render_q_values_chart(q_vals)
                st.plotly_chart(fig_q, use_container_width=True, config={"displayModeBar": False}, key="q_vals_dqn")

            elif name == "A*":
                path_len = len(astar_agent.last_path) if hasattr(astar_agent, "last_path") else 0
                st.markdown(
                    f"""
                    <div style="padding:8px 12px; background:#111827; border-radius:6px; border:1px solid #283548; margin-bottom:6px;">
                        <span style="font-size:11px; color:#94a3b8;">Topological Waypoints Ahead:</span>
                        <b style="color:#00d4ff; margin-left:8px;">{path_len} corridor cells</b>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ---------------------------------------------------------
    # Auto-Play Simulation Step Execution
    # ---------------------------------------------------------
    if st.session_state.is_playing:
        all_finished = step_arena(astar_agent, dqn_agent, hybrid_agent)
        if all_finished:
            st.session_state.is_playing = False
            st.toast("Simulation episode completed!", icon="🏁")
        time.sleep(1.0 / max(1, fps))
        st.rerun()


# =========================================================
# TAB 2: Multi-AMR Fleet Operations
# =========================================================
with tab2:
    st.markdown("### Multi-AMR Fleet Operations & Space-Time Deconfliction")
    st.caption("Decentralized coordinated routing with Reservation Table booking to eliminate vertex collisions and head-on edge swaps.")

    # Fleet State Management
    if "fleet_env" not in st.session_state or st.session_state.fleet_env.level != selected_level:
        num_fleet_amrs = 3
        st.session_state.fleet_env = MultiAgentWarehouseEnv(num_robots=num_fleet_amrs, level=selected_level)
        st.session_state.fleet_obs, _ = st.session_state.fleet_env.reset(seed=selected_seed)
        st.session_state.fleet_coordinator = FleetCoordinator(num_robots=num_fleet_amrs)
        st.session_state.fleet_coordinator.plan_fleet(st.session_state.fleet_env)
        st.session_state.fleet_playing = False

    fleet_env = st.session_state.fleet_env
    fleet_coordinator = st.session_state.fleet_coordinator
    fleet_obs = st.session_state.fleet_obs

    # Fleet Controls
    fl_col1, fl_col2, fl_col3 = st.columns([2, 2, 4])
    with fl_col1:
        if st.session_state.get("fleet_playing", False):
            if st.button("⏸ Pause Fleet", key="btn_pause_fleet", use_container_width=True):
                st.session_state.fleet_playing = False
                st.rerun()
        else:
            if st.button("▶ Auto-Run Fleet", key="btn_play_fleet", use_container_width=True):
                st.session_state.fleet_playing = True
                st.rerun()

    with fl_col2:
        if st.button("⏭ Fleet Step (+1)", key="btn_step_fleet", use_container_width=True):
            st.session_state.fleet_playing = False
            actions = fleet_coordinator.select_actions(fleet_env, fleet_obs)
            next_obs, rewards, term, trunc, info = fleet_env.step(actions)
            st.session_state.fleet_obs = next_obs
            st.rerun()

    with fl_col3:
        if st.button("🔄 Reset Fleet Arena", key="btn_reset_fleet", use_container_width=True):
            st.session_state.fleet_playing = False
            st.session_state.fleet_obs, _ = fleet_env.reset(seed=selected_seed)
            fleet_coordinator.plan_fleet(fleet_env)
            st.rerun()

    # Fleet Telemetry Cards
    amr_cols = st.columns(len(fleet_env.robots))
    robot_colors = ["#00d4ff", "#a855f7", "#10b981", "#facc15", "#f43f5e"]
    for idx, rob in enumerate(fleet_env.robots):
        color = robot_colors[idx % len(robot_colors)]
        with amr_cols[idx]:
            status_text = "DELIVERING PKG" if rob.has_package else "SEEKING PKG"
            st.markdown(
                f"""
                <div style="padding:10px 14px; background:#111827; border-radius:8px; border:1px solid {color}44; margin-bottom:8px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <b style="color:{color}; font-size:13px;">AMR-{idx}</b>
                        <span style="font-size:10px; color:#e2e8f0; background:{color}33; padding:2px 8px; border-radius:10px;">{status_text}</span>
                    </div>
                    <div style="font-size:11px; color:#94a3b8; margin-top:6px;">
                        Pos: <code style="color:#ffffff;">{rob.pos}</code> | Goal: <code style="color:#ffffff;">{rob.target_pos}</code>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Render Multi-AMR Arena
    fig_fleet = render_fleet_grid(fleet_env, fleet_coordinator.robot_paths)
    st.plotly_chart(fig_fleet, use_container_width=True, key="fig_fleet_arena")

    # Fleet Stats Bar
    st.markdown(
        f"""
        <div style="display:flex; justify-content:space-around; background:#111827; padding:12px; border-radius:8px; border:1px solid #283548; font-size:12px;">
            <span>⏱ <b>Fleet Step:</b> <code style="color:#00d4ff;">{fleet_env.step_count} / {fleet_env.max_steps}</code></span>
            <span>📦 <b>Completed Deliveries:</b> <code style="color:#10b981;">{fleet_env.total_fleet_deliveries}</code></span>
            <span>💥 <b>Inter-Robot Collisions:</b> <code style="color:#f43f5e;">{fleet_env.total_inter_robot_collisions}</code></span>
            <span>⚡ <b>Dynamic Worker Impacts:</b> <code style="color:#f59e0b;">{fleet_env.total_obstacle_collisions}</code></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Fleet Auto-Play Loop
    if st.session_state.get("fleet_playing", False):
        actions = fleet_coordinator.select_actions(fleet_env, fleet_obs)
        next_obs, rewards, term, trunc, info = fleet_env.step(actions)
        st.session_state.fleet_obs = next_obs
        if all(trunc.values()):
            st.session_state.fleet_playing = False
            st.toast("Fleet simulation reached maximum horizon!", icon="🏁")
        time.sleep(1.0 / max(1, fps))
        st.rerun()


# =========================================================
# TAB 3: Benchmark & Convergence Explorer
# =========================================================
with tab3:
    st.markdown("### Quantitative Benchmarking Across 2,000 Seed-Locked Episodes")
    st.caption("Data source: `experiments/results/benchmark_summary.csv` (100 seed-locked episodes per level per agent)")

    df_summary, df_raw = load_benchmark_data()

    if df_summary is not None:
        # Summary Metrics Table
        st.dataframe(
            df_summary.style.format(
                {
                    "success_rate_pct": "{:.1f}%",
                    "avg_steps_success": "{:.1f}",
                    "avg_steps_all": "{:.1f}",
                    "avg_collisions": "{:.2f}",
                    "avg_reward": "{:+.1f}",
                    "avg_latency_ms": "{:.2f} ms",
                }
            ),
            use_container_width=True,
        )

        st.markdown("---")

        # Interactive Comparison Charts with Cyber Palette
        col_c1, col_c2 = st.columns(2)

        cyber_palette = {
            "A*": "#0284c7",
            "Q-Learning": "#d29922",
            "Double DQN": "#f43f5e",
            "Hybrid (A*+DDQN)": "#10b981",
        }

        with col_c1:
            fig_succ = px.bar(
                df_summary,
                x="level",
                y="success_rate_pct",
                color="agent",
                barmode="group",
                title="Mission Success Rate (%) across Curriculum Levels",
                color_discrete_map=cyber_palette,
                labels={"level": "Curriculum Level", "success_rate_pct": "Success Rate (%)"},
            )
            fig_succ.update_layout(plot_bgcolor="#111827", paper_bgcolor="#111827", font=dict(color="#e2e8f0"))
            st.plotly_chart(fig_succ, use_container_width=True, key="bench_chart_success")

        with col_c2:
            fig_col = px.bar(
                df_summary,
                x="level",
                y="avg_collisions",
                color="agent",
                barmode="group",
                title="Average Collisions per Episode",
                color_discrete_map=cyber_palette,
                labels={"level": "Curriculum Level", "avg_collisions": "Collisions"},
            )
            fig_col.update_layout(plot_bgcolor="#111827", paper_bgcolor="#111827", font=dict(color="#e2e8f0"))
            st.plotly_chart(fig_col, use_container_width=True, key="bench_chart_collisions")

        col_c3, col_c4 = st.columns(2)
        with col_c3:
            fig_steps = px.line(
                df_summary,
                x="level",
                y="avg_steps_success",
                color="agent",
                markers=True,
                title="Path Efficiency (Avg Steps on Successful Deliveries)",
                color_discrete_map=cyber_palette,
                labels={"level": "Curriculum Level", "avg_steps_success": "Steps to Delivery"},
            )
            fig_steps.update_layout(plot_bgcolor="#111827", paper_bgcolor="#111827", font=dict(color="#e2e8f0"))
            st.plotly_chart(fig_steps, use_container_width=True, key="bench_chart_steps")

        with col_c4:
            fig_lat = px.bar(
                df_summary,
                x="level",
                y="avg_latency_ms",
                color="agent",
                barmode="group",
                title="Average Decision Latency (Milliseconds)",
                color_discrete_map=cyber_palette,
                labels={"level": "Curriculum Level", "avg_latency_ms": "Latency (ms)"},
            )
            fig_lat.update_layout(plot_bgcolor="#111827", paper_bgcolor="#111827", font=dict(color="#e2e8f0"))
            st.plotly_chart(fig_lat, use_container_width=True, key="bench_chart_latency")

        st.markdown("---")
        st.markdown("#### Matplotlib Training Convergence Curves")
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            p_l2 = PLOT_DIR / "ddqn_level2_curve.png"
            if p_l2.is_file():
                st.image(str(p_l2), caption="Double DQN Level 2 Convergence (87% Success)")
        with c_p2:
            p_l4 = PLOT_DIR / "ddqn_level4_curve.png"
            if p_l4.is_file():
                st.image(str(p_l4), caption="Double DQN Level 4 Curriculum Transfer Curve")

    else:
        st.warning("Benchmark results not found in `experiments/results/`. Run `python training/evaluate.py` to generate.")


# =========================================================
# TAB 4: System Architecture & Technical MDP Reference
# =========================================================
with tab4:
    st.markdown("### System Architecture & Technical Specifications")

    st.markdown(
        r"""
        #### 1. Predictive Hybrid Arbitration Engine Pipeline
        ```
                              Warehouse Observation (54-dim)
                                           │
                      ┌────────────────────┴────────────────────┐
                      ▼                                         ▼
           Fog-of-War Perceived Grid                     State Vector
                      │                                         │
                      ▼                                         ▼
              Global A* Planner                        Double DQN Network
           (Topological Aisles Route)                 (Reactive Evasion)
                      │                                         │
                      └────────────────────┬────────────────────┘
                                           │
                                           ▼
                       Predictive Hazard Assessment:
               ┌────────────────────────────────────────────────────────┐
               │ - Visible worker in path intersection (next 3 cells)?  │
               │ - Imminent collision threat (dist <= 2, unseparated)?  │
               │ - A* path completely blocked (length == 0)?            │
               └──────────────┬──────────────────────────┬──────────────┘
                              │ No                       │ Yes
                              ▼                          ▼
                       Safe Corridor               Local Hazard
                      [Mode: "ASTAR"]         [Mode: "DDQN_HAZARD"]
                              │                          │
                              └────────────┬─────────────┘
                                           ▼
                                  Discrete Action (0..4)
        ```

        #### 2. Formal MDP Formulation
        - **State Space**: $\mathcal{S} \in \mathbb{R}^{54}$ consisting of:
          - $5$ Normalized Pose & Target Features: $\left[ \frac{r_{\text{robot}}}{N}, \frac{c_{\text{robot}}}{N}, \frac{r_{\text{target}}}{N}, \frac{c_{\text{target}}}{N}, \mathbb{I}(\text{has\_pkg}) \right]$
          - $49$ Flattened Cells: $7 \times 7$ egocentric sensor patch centered on AMR ($\text{radius}=3$), padded with wall codes outside bounds.
        - **Action Space**: $\mathcal{A} \in \{0: \text{Up}, 1: \text{Down}, 2: \text{Left}, 3: \text{Right}, 4: \text{Wait}\}$.
        - **Reward Function**:
          $$R(s, a, s') = -1.0 + \Delta \Phi_{\text{Manhattan}} + R_{\text{collision}} + R_{\text{pickup}} + R_{\text{delivery}} + R_{\text{timeout}}$$
          - $\Delta \Phi = +2.0 \times (d_{\text{prev}} - d_{\text{new}})$ (Potential-based progress shaping)
          - Collision with walls or moving workers: $-10.0$
          - Consecutive intentional waits streak $> 2$: $-2.0$
          - Package pickup: $+20.0$
          - Successful delivery: $+100.0$
          - Episode timeout ($250$ steps): $-50.0$
        """
    )
