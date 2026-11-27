"""
Seed-Locked Quantitative Benchmarking and Ablation Evaluation for AWI.
Evaluates A*, Tabular Q-Learning, Double DQN, and Hybrid A*+DDQN across curriculum levels.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from environment.warehouse import WarehouseEnv
from agents.astar_agent import AStarAgent
from agents.qlearning_agent import QLearningAgent
from agents.dqn_agent import DDQNAgent
from agents.hybrid_agent import HybridAgent
from training.config import CHECKPOINT_DIR, PLOT_DIR


def load_agent(agent_name: str, level: int, checkpoint_dir: Path):
    """Initializes and loads agent weights with fallback strategy."""
    if agent_name == "A*":
        return AStarAgent(avoid_dynamic=True)

    if agent_name == "Q-Learning":
        agent = QLearningAgent()
        # Fallback priority: current level -> level 2 -> level 1
        candidates = [
            checkpoint_dir / f"qlearning_level{level}.pkl",
            checkpoint_dir / "qlearning_level2.pkl",
            checkpoint_dir / "qlearning_level1.pkl",
        ]
        for ckpt in candidates:
            if ckpt.is_file():
                agent.load(ckpt)
                break
        return agent

    if agent_name == "Double DQN":
        agent = DDQNAgent()
        agent.epsilon = 0.05  # Standard evaluation exploration temperature
        candidates = [
            checkpoint_dir / f"ddqn_level{level}.pt",
            checkpoint_dir / "ddqn_level4.pt",
            checkpoint_dir / "ddqn_level2.pt",
        ]
        for ckpt in candidates:
            if ckpt.is_file():
                agent.load(ckpt)
                agent.epsilon = 0.05
                break
        return agent

    if agent_name == "Hybrid (A*+DDQN)":
        agent = HybridAgent()
        candidates = [
            checkpoint_dir / f"ddqn_level{level}.pt",
            checkpoint_dir / "ddqn_level4.pt",
            checkpoint_dir / "ddqn_level2.pt",
        ]
        for ckpt in candidates:
            if ckpt.is_file():
                agent.load(ckpt)
                agent.dqn.epsilon = 0.05
                break
        return agent

    raise ValueError(f"Unknown agent name: {agent_name}")


def run_episode(agent, agent_name: str, env: WarehouseEnv, obs: np.ndarray) -> Tuple[bool, int, int, float, float]:
    """Runs a single episode and returns (success, steps, collisions, reward, mean_latency_ms)."""
    done = False
    ep_reward = 0.0
    latencies = []

    while not done:
        t0 = time.perf_counter()
        if agent_name == "A*":
            action = agent.select_action(env)
        elif agent_name == "Q-Learning":
            action = agent.select_action(obs, training=False)
        elif agent_name == "Double DQN":
            action = agent.select_action(obs, training=False)
        elif agent_name == "Hybrid (A*+DDQN)":
            action = agent.select_action(env, obs, training=False)
        else:
            action = 4
        latencies.append((time.perf_counter() - t0) * 1000.0)

        next_obs, reward, terminated, truncated, info = env.step(action)
        obs = next_obs
        ep_reward += reward
        done = terminated or truncated

    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    is_success = bool(terminated)
    return is_success, env.step_count, env.collisions, ep_reward, mean_lat


def run_benchmark(
    levels: List[int],
    episodes: int = 100,
    base_seed: int = 1000,
    output_dir: Optional[Path] = None,
    plot_path: Optional[Path] = None,
    checkpoint_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Executes seed-locked benchmark across agents and curriculum levels."""
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent.parent / "experiments" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    if plot_path is None:
        plot_path = PLOT_DIR / "agent_comparison.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    if checkpoint_dir is None:
        checkpoint_dir = CHECKPOINT_DIR

    agent_names = ["A*", "Q-Learning", "Double DQN", "Hybrid (A*+DDQN)"]
    records = []

    print(f"\n=========================================================================")
    print(f"  AWI Seed-Locked Benchmark: Levels {levels} | {episodes} Episodes/Level")
    print(f"=========================================================================\n")

    for level in levels:
        print(f">>> Evaluating Curriculum Level {level}...")
        for ep_idx in range(episodes):
            ep_seed = base_seed + level * 10000 + ep_idx

            for agent_name in agent_names:
                env = WarehouseEnv(level=level, max_steps=250)
                obs, info = env.reset(seed=ep_seed)

                agent = load_agent(agent_name, level, checkpoint_dir)
                success, steps, collisions, reward, lat_ms = run_episode(agent, agent_name, env, obs)

                records.append({
                    "level": level,
                    "agent": agent_name,
                    "episode": ep_idx + 1,
                    "seed": ep_seed,
                    "success": 1 if success else 0,
                    "steps": steps,
                    "collisions": collisions,
                    "total_reward": reward,
                    "mean_latency_ms": lat_ms,
                })

    df_raw = pd.DataFrame(records)
    raw_path = output_dir / "raw_episodes.csv"
    df_raw.to_csv(raw_path, index=False)
    print(f"--> Raw episodes saved to: {raw_path}")

    # Compute Benchmark Summary
    summary_list = []
    for (lvl, ag), group in df_raw.groupby(["level", "agent"], sort=False):
        succ_group = group[group["success"] == 1]
        succ_rate = float(group["success"].mean() * 100.0)
        avg_steps_succ = float(succ_group["steps"].mean()) if len(succ_group) > 0 else np.nan
        avg_steps_all = float(group["steps"].mean())
        avg_col = float(group["collisions"].mean())
        avg_rew = float(group["total_reward"].mean())
        avg_lat = float(group["mean_latency_ms"].mean())

        summary_list.append({
            "level": lvl,
            "agent": ag,
            "success_rate_pct": succ_rate,
            "avg_steps_success": avg_steps_succ,
            "avg_steps_all": avg_steps_all,
            "avg_collisions": avg_col,
            "avg_reward": avg_rew,
            "avg_latency_ms": avg_lat,
        })

    df_summary = pd.DataFrame(summary_list)
    summary_path = output_dir / "benchmark_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    print(f"--> Benchmark summary saved to: {summary_path}")

    # Generate Publication Plot
    generate_benchmark_plot(df_summary, levels, plot_path)
    print(f"--> Agent comparison plot saved to: {plot_path}\n")

    # Display Clean Formatted Table
    print("\n" + "=" * 92)
    print("                    AUTONOMOUS WAREHOUSE INTELLIGENCE (AWI) BENCHMARK SUMMARY")
    print("=" * 92)
    display_df = df_summary.copy()
    display_df["success_rate_pct"] = display_df["success_rate_pct"].map("{:.1f}%".format)
    display_df["avg_steps_success"] = display_df["avg_steps_success"].map(lambda x: f"{x:.1f}" if pd.notnull(x) else "N/A")
    display_df["avg_steps_all"] = display_df["avg_steps_all"].map("{:.1f}".format)
    display_df["avg_collisions"] = display_df["avg_collisions"].map("{:.2f}".format)
    display_df["avg_reward"] = display_df["avg_reward"].map("{:+.1f}".format)
    display_df["avg_latency_ms"] = display_df["avg_latency_ms"].map("{:.2f} ms".format)
    print(display_df.to_string(index=False))
    print("=" * 92 + "\n")

    return df_raw, df_summary


def generate_benchmark_plot(df_summary: pd.DataFrame, levels: List[int], save_path: Path):
    """Generates a 3-panel publication comparison figure."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))

    color_palette = {
        "A*": "#2563eb",               # Blue
        "Q-Learning": "#d97706",       # Amber
        "Double DQN": "#dc2626",       # Red
        "Hybrid (A*+DDQN)": "#16a34a", # Emerald Green
    }
    marker_palette = {"A*": "o", "Q-Learning": "s", "Double DQN": "^", "Hybrid (A*+DDQN)": "D"}

    agents = ["A*", "Q-Learning", "Double DQN", "Hybrid (A*+DDQN)"]

    # Subplot 1: Success Rate (%)
    for ag in agents:
        sub = df_summary[df_summary["agent"] == ag]
        if not sub.empty:
            ax1.plot(
                sub["level"],
                sub["success_rate_pct"],
                label=ag,
                color=color_palette[ag],
                marker=marker_palette[ag],
                linewidth=2.2,
                markersize=6,
            )
    ax1.set_title("Mission Success Rate (%)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Curriculum Level", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Success Rate (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(-5, 105)
    ax1.set_xticks(levels)
    ax1.legend(loc="lower left", framealpha=0.9)
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Subplot 2: Average Collisions
    for ag in agents:
        sub = df_summary[df_summary["agent"] == ag]
        if not sub.empty:
            ax2.plot(
                sub["level"],
                sub["avg_collisions"],
                label=ag,
                color=color_palette[ag],
                marker=marker_palette[ag],
                linewidth=2.2,
                markersize=6,
            )
    ax2.set_title("Average Collisions per Episode", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Curriculum Level", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Collisions", fontsize=10, fontweight="bold")
    ax2.set_xticks(levels)
    ax2.grid(True, linestyle="--", alpha=0.6)

    # Subplot 3: Avg Steps (Successful Deliveries)
    for ag in agents:
        sub = df_summary[df_summary["agent"] == ag].copy()
        sub = sub[pd.notnull(sub["avg_steps_success"])]
        if not sub.empty:
            ax3.plot(
                sub["level"],
                sub["avg_steps_success"],
                label=ag,
                color=color_palette[ag],
                marker=marker_palette[ag],
                linewidth=2.2,
                markersize=6,
            )
    ax3.set_title("Path Efficiency (Steps to Delivery)", fontsize=12, fontweight="bold", pad=10)
    ax3.set_xlabel("Curriculum Level", fontsize=10, fontweight="bold")
    ax3.set_ylabel("Steps", fontsize=10, fontweight="bold")
    ax3.set_xticks(levels)
    ax3.grid(True, linestyle="--", alpha=0.6)

    plt.suptitle("Autonomous Warehouse Intelligence (AWI) — Agent Benchmarking & Ablation", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="AWI Seed-Locked Benchmark Evaluator")
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="Levels to benchmark")
    parser.add_argument("--episodes", type=int, default=100, help="Episodes per level per agent")
    parser.add_argument("--base-seed", type=int, default=1000, help="Base seed for reproducibility")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save CSV results")
    parser.add_argument("--plot-path", type=str, default=None, help="Path to save comparison figure")
    args = parser.parse_args()

    out_dir = Path(args.output_dir) if args.output_dir else None
    plot_p = Path(args.plot_path) if args.plot_path else None

    run_benchmark(
        levels=args.levels,
        episodes=args.episodes,
        base_seed=args.base_seed,
        output_dir=out_dir,
        plot_path=plot_p,
    )


if __name__ == "__main__":
    main()
