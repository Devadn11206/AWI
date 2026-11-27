"""
Training script with convergence tracking and plotting for Tabular Q-Learning.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Ensure autonomous-warehouse-intelligence root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless plotting
import matplotlib.pyplot as plt
import numpy as np

from environment.warehouse import WarehouseEnv
from agents.qlearning_agent import QLearningAgent
from training.config import (
    DEFAULT_SEED,
    ALPHA,
    GAMMA,
    EPSILON_START,
    EPSILON_MIN,
    EPSILON_DECAY,
    EPISODES_LEVEL1,
    EPISODES_LEVEL2,
    CHECKPOINT_DIR,
    PLOT_DIR,
)


def train(
    level: int = 1,
    episodes: int = 1500,
    seed: int = DEFAULT_SEED,
    save_path: str = None,
    plot_path: str = None,
) -> Tuple[QLearningAgent, Dict[str, List[float]]]:
    """
    Trains QLearningAgent on WarehouseEnv(level=level, max_steps=200).
    Tracks reward, delivery success, steps, and collisions.
    """
    env = WarehouseEnv(level=level, max_steps=200)
    agent = QLearningAgent(
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon_start=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        epsilon_decay=EPSILON_DECAY,
        seed=seed,
    )

    history = {
        "rewards": [],
        "success": [],
        "steps": [],
        "collisions": [],
    }

    print(f"=== Starting Q-Learning Training: Level {level} | {episodes} Episodes | Seed {seed} ===")

    for ep in range(1, episodes + 1):
        ep_seed = seed + ep * 1000
        obs, info = env.reset(seed=ep_seed)
        done = False
        ep_reward = 0.0

        while not done:
            action = agent.select_action(obs, training=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.update(obs, action, reward, next_obs, terminated)

            obs = next_obs
            ep_reward += reward
            done = terminated or truncated

        agent.decay_epsilon()

        is_success = 1.0 if terminated else 0.0
        history["rewards"].append(ep_reward)
        history["success"].append(is_success)
        history["steps"].append(float(env.step_count))
        history["collisions"].append(float(env.collisions))

        if ep % 100 == 0 or ep == episodes:
            recent_reward = np.mean(history["rewards"][-50:])
            recent_success = np.mean(history["success"][-50:]) * 100.0
            print(
                f"Episode {ep:4d}/{episodes} | "
                f"Avg Reward (last 50): {recent_reward:6.1f} | "
                f"Success Rate: {recent_success:5.1f}% | "
                f"Epsilon: {agent.epsilon:.3f} | "
                f"States: {len(agent.q_table)}"
            )

    # Save Checkpoint
    checkpoint_file = (
        Path(save_path)
        if save_path
        else CHECKPOINT_DIR / f"qlearning_level{level}.pkl"
    )
    agent.save(checkpoint_file)
    print(f"--> Checkpoint saved to: {checkpoint_file}")

    # Plot Convergence Curve
    figure_file = (
        Path(plot_path)
        if plot_path
        else PLOT_DIR / f"qlearning_level{level}_curve.png"
    )
    generate_convergence_plot(history, level, figure_file)
    print(f"--> Convergence plot saved to: {figure_file}")

    # Final 100-episode greedy evaluation
    evaluate(agent, level=level, eval_episodes=100, seed=seed + 99999)

    return agent, history


def generate_convergence_plot(
    history: Dict[str, List[float]], level: int, save_path: Path
) -> None:
    """Generates a clean 2-panel Matplotlib convergence plot."""
    rewards = np.array(history["rewards"])
    success = np.array(history["success"]) * 100.0
    episodes = np.arange(1, len(rewards) + 1)

    window = 50
    reward_ma = np.convolve(rewards, np.ones(window) / window, mode="valid")
    success_ma = np.convolve(success, np.ones(window) / window, mode="valid")
    ma_episodes = np.arange(window, len(rewards) + 1)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Panel 1: Episodic Return
    ax1.plot(episodes, rewards, color="#94a3b8", alpha=0.35, label="Raw Return")
    if len(reward_ma) > 0:
        ax1.plot(ma_episodes, reward_ma, color="#2563eb", linewidth=2.0, label="50-Ep Moving Avg")
    ax1.set_ylabel("Episodic Return", fontsize=11, fontweight="bold")
    ax1.set_title(f"AWI Tabular Q-Learning Convergence — Level {level}", fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Panel 2: Rolling Delivery Success Rate
    ax2.plot(episodes, success, color="#cbd5e1", alpha=0.25, label="Raw Success")
    if len(success_ma) > 0:
        ax2.plot(ma_episodes, success_ma, color="#16a34a", linewidth=2.0, label="50-Ep Success Rate (%)")
    ax2.set_xlabel("Episode", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Success Rate (%)", fontsize=11, fontweight="bold")
    ax2.set_ylim(-5, 105)
    ax2.legend(loc="lower right")
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()


def evaluate(
    agent: QLearningAgent, level: int = 1, eval_episodes: int = 100, seed: int = 50000
) -> Dict[str, float]:
    """Pure greedy evaluation across specified episodes."""
    env = WarehouseEnv(level=level, max_steps=200)
    successes = 0
    total_steps = 0
    total_collisions = 0

    for ep in range(eval_episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        while not done:
            action = agent.select_action(obs, training=False)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        if terminated:
            successes += 1
        total_steps += env.step_count
        total_collisions += env.collisions

    success_rate = (successes / eval_episodes) * 100.0
    avg_steps = total_steps / eval_episodes
    avg_collisions = total_collisions / eval_episodes

    print("\n--- Final Greedy Evaluation Summary (100 Episodes) ---")
    print(f"Level: {level}")
    print(f"Success Rate:   {success_rate:6.2f}%")
    print(f"Avg Steps:      {avg_steps:6.2f}")
    print(f"Avg Collisions: {avg_collisions:6.2f}")
    print("------------------------------------------------------\n")

    return {
        "success_rate": success_rate,
        "avg_steps": avg_steps,
        "avg_collisions": avg_collisions,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Tabular Q-Learning on AWI WarehouseEnv")
    parser.add_argument("--level", type=int, default=1, choices=[1, 2, 3, 4, 5], help="Curriculum level")
    parser.add_argument("--episodes", type=int, default=None, help="Number of training episodes")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Reproducibility seed")
    parser.add_argument("--save-path", type=str, default=None, help="Path to save Q-table pickle")
    parser.add_argument("--plot-path", type=str, default=None, help="Path to save convergence figure")
    args = parser.parse_args()

    default_episodes = EPISODES_LEVEL1 if args.level == 1 else EPISODES_LEVEL2
    episodes = args.episodes or default_episodes

    train(
        level=args.level,
        episodes=episodes,
        seed=args.seed,
        save_path=args.save_path,
        plot_path=args.plot_path,
    )


if __name__ == "__main__":
    main()
