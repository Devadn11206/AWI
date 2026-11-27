"""
Unit tests for Seed-Locked Quantitative Benchmarking (Phase 6).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from environment.warehouse import WarehouseEnv
from training.evaluate import run_benchmark, load_agent, run_episode


class TestBenchmarkEvaluation:
    """Tests verifying seed-locked determinism and smoke benchmark generation."""

    def test_seed_locked_environment_resets_identical_spawns(self):
        """1. Seed-locked environment resets produce identical robot_pos, package_pos, and delivery_pos across all 4 agents."""
        ep_seed = 4242
        level = 4

        spawns = []
        for _ in range(4):
            env = WarehouseEnv(level=level, max_steps=250)
            obs, info = env.reset(seed=ep_seed)
            spawns.append((env.robot_pos, env.package_pos, env.delivery_pos, [d.pos for d in env.dynamic_obstacles]))

        # Verify all 4 resets produced byte-for-byte identical layouts and entity coordinates
        base = spawns[0]
        for s in spawns[1:]:
            assert s[0] == base[0], f"Robot pos mismatch: {s[0]} vs {base[0]}"
            assert s[1] == base[1], f"Package pos mismatch: {s[1]} vs {base[1]}"
            assert s[2] == base[2], f"Delivery pos mismatch: {s[2]} vs {base[2]}"
            assert s[3] == base[3], f"Dynamic obstacle mismatch: {s[3]} vs {base[3]}"

    def test_smoke_benchmark_generates_valid_csvs_and_plot(self, tmp_path: Path):
        """2. Fast 2-episode smoke benchmark across Levels 1 and 2 generates valid raw_episodes.csv, benchmark_summary.csv, and agent_comparison.png."""
        output_dir = tmp_path / "results"
        plot_path = tmp_path / "plots" / "agent_comparison.png"

        df_raw, df_summary = run_benchmark(
            levels=[1, 2],
            episodes=2,
            base_seed=999,
            output_dir=output_dir,
            plot_path=plot_path,
        )

        # Verify files created
        raw_csv = output_dir / "raw_episodes.csv"
        summary_csv = output_dir / "benchmark_summary.csv"

        assert raw_csv.is_file(), "raw_episodes.csv was not created"
        assert summary_csv.is_file(), "benchmark_summary.csv was not created"
        assert plot_path.is_file(), "agent_comparison.png was not created"

        # Verify raw columns and row count: 2 levels * 2 episodes * 4 agents = 16 rows
        expected_raw_cols = [
            "level", "agent", "episode", "seed", "success", "steps", "collisions", "total_reward", "mean_latency_ms"
        ]
        assert list(df_raw.columns) == expected_raw_cols
        assert len(df_raw) == 16

        # Verify summary columns and row count: 2 levels * 4 agents = 8 rows
        expected_summary_cols = [
            "level", "agent", "success_rate_pct", "avg_steps_success", "avg_steps_all", "avg_collisions", "avg_reward", "avg_latency_ms"
        ]
        assert list(df_summary.columns) == expected_summary_cols
        assert len(df_summary) == 8

        # Check values are finite numbers
        assert df_summary["success_rate_pct"].between(0.0, 100.0).all()
        assert (df_summary["avg_collisions"] >= 0.0).all()
        assert (df_summary["avg_latency_ms"] >= 0.0).all()
