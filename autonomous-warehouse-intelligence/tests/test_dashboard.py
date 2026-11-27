"""
Unit tests for Streamlit Dashboard helper functions (Phase 7).
"""

from pathlib import Path
import pandas as pd
import pytest

from visualization.dashboard import (
    get_agents,
    load_benchmark_data,
    init_arena_state,
    step_arena,
    render_warehouse_grid,
    render_q_values_chart,
)
from environment.warehouse import WarehouseEnv
import streamlit as st


class TestDashboardHelpers:
    """Verifies dashboard state management, agent loading, and rendering helpers."""

    def test_get_agents_loads_cleanly(self):
        """1. get_agents returns valid AStarAgent, DDQNAgent, and HybridAgent instances."""
        astar, dqn, hybrid = get_agents(level=4)
        assert astar is not None
        assert dqn is not None
        assert hybrid is not None
        assert hasattr(astar, "select_action")
        assert hasattr(dqn, "select_action")
        assert hasattr(hybrid, "select_action")

    def test_load_benchmark_data_returns_dataframes(self):
        """2. load_benchmark_data loads benchmark_summary.csv and raw_episodes.csv."""
        df_summary, df_raw = load_benchmark_data()
        assert df_summary is not None, "benchmark_summary.csv failed to load"
        assert df_raw is not None, "raw_episodes.csv failed to load"
        assert "success_rate_pct" in df_summary.columns
        assert "mean_latency_ms" in df_raw.columns

    def test_init_arena_and_step_arena_synchronized(self):
        """3. init_arena_state and step_arena step all 3 agents synchronously."""
        init_arena_state(level=2, seed=42)
        assert "arena" in st.session_state
        arena = st.session_state.arena

        # Check all 3 environments have identical robot start pos
        p_astar = arena["envs"]["A*"].robot_pos
        p_dqn = arena["envs"]["Double DQN"].robot_pos
        p_hybrid = arena["envs"]["Hybrid A*+DDQN"].robot_pos
        assert p_astar == p_dqn == p_hybrid

        astar_agent, dqn_agent, hybrid_agent = get_agents(level=2)
        done = step_arena(astar_agent, dqn_agent, hybrid_agent)
        assert arena["step_count"] == 1
        assert len(arena["histories"]["A*"]["trajectory"]) == 2

    def test_plotly_figures_generate_cleanly(self):
        """4. render_warehouse_grid and render_q_values_chart generate valid Plotly figures."""
        env = WarehouseEnv(level=2)
        env.reset(seed=42)

        fig_grid = render_warehouse_grid(env, [env.robot_pos], "Test Agent")
        assert fig_grid is not None
        assert len(fig_grid.data) >= 3

        import numpy as np
        q_vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        fig_q = render_q_values_chart(q_vals)
        assert fig_q is not None
        assert len(fig_q.data) == 1
