"""
Curriculum training script for Double DQN on Autonomous Warehouse Intelligence (AWI).
Supports warm-starting from earlier curriculum levels.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from environment.warehouse import WarehouseEnv
from agents.dqn_agent import DDQNAgent
from training.config import (
    DEFAULT_SEED,
    CHECKPOINT_DIR,
    PLOT_DIR,
    DQN_LR,
    DQN_GAMMA,
    DQN_BATCH_SIZE,
    DQN_BUFFER_CAPACITY,
    DQN_MIN_REPLAY_SIZE,
    DQN_TARGET_SYNC_FREQ,
    DQN_EPS_START,
    DQN_EPS_MIN,
    DQN_EPS_DECAY,
    DQN_GRAD_CLIP,
)


def train_dqn(
    level: int = 2,
    episodes: int = 1500,
    seed: int = DEFAULT_SEED,
    pretrained: Optional[str] = None,
    save_path: Optional[str] = None,
    plot_path: Optional[str] = None,
) -> Tuple[DDQNAgent, Dict[str, List[float]]]:
    """
    Trains DDQNAgent on WarehouseEnv(level=level).
    Optionally warm-starts weights from a pretrained checkpoint.
    """
    # Check if pretrained file actually exists before adjusting epsilon
    has_valid_pretrained = False
    if pretrained:
        pretrained_path = Path(pretrained)
        if pretrained_path.is_file():
            has_valid_pretrained = True
        else:
            print(f"Warning: Pretrained checkpoint '{pretrained}' not found. Training from scratch with full exploration.")

    init_eps = 0.60 if has_valid_pretrained else DQN_EPS_START
    eps_decay = 0.9985 if level >= 3 else DQN_EPS_DECAY
    eps_min = 0.08 if level >= 3 else DQN_EPS_MIN

    env = WarehouseEnv(level=level)
    agent = DDQNAgent(
        lr=DQN_LR,
        gamma=DQN_GAMMA,
        batch_size=DQN_BATCH_SIZE,
        buffer_capacity=DQN_BUFFER_CAPACITY,
        min_replay_size=DQN_MIN_REPLAY_SIZE,
        target_sync_freq=DQN_TARGET_SYNC_FREQ,
        epsilon_start=init_eps,
        epsilon_min=eps_min,
        epsilon_decay=eps_decay,
        grad_clip=DQN_GRAD_CLIP,
        seed=seed,
    )

    if has_valid_pretrained:
        print(f"--> Warm-starting network weights from: {pretrained_path}")
        agent.load(pretrained_path)
        agent.epsilon = init_eps

    print(f"Device: {agent.device} | Level: {level} | Episodes: {episodes} | Seed: {seed}")

    history = {
        "rewards": [],
        "success": [],
        "steps": [],
        "collisions": [],
        "loss": [],
    }

    train_step_counter = 0
    train_freq = 4  # Standard DQN update cadence for sample stability

    for ep in range(1, episodes + 1):
        obs, info = env.reset(seed=seed + ep * 100)
        done = False
        ep_reward = 0.0
        losses = []

        while not done:
            action = agent.select_action(obs, training=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.store_transition(obs, action, reward, next_obs, terminated)

            train_step_counter += 1
            if train_step_counter % train_freq == 0:
                loss = agent.train_step()
                if loss is not None:
                    losses.append(loss)

            obs = next_obs
            ep_reward += reward
            done = terminated or truncated

        agent.decay_epsilon()

        history["rewards"].append(ep_reward)
        history["success"].append(1.0 if terminated else 0.0)
        history["steps"].append(float(env.step_count))
        history["collisions"].append(float(env.collisions))
        history["loss"].append(float(np.mean(losses)) if losses else 0.0)

        if ep % 50 == 0 or ep == episodes:
            mean_r = np.mean(history["rewards"][-50:])
            succ_r = np.mean(history["success"][-50:]) * 100.0
            mean_loss = np.mean(history["loss"][-50:])
            print(
                f"Episode {ep:4d}/{episodes} | "
                f"Avg Reward: {mean_r:6.1f} | "
                f"Success Rate: {succ_r:5.1f}% | "
                f"Epsilon: {agent.epsilon:.3f} | "
                f"Loss: {mean_loss:.4f} | "
                f"Buffer: {len(agent.memory)}"
            )

    # Save Checkpoint
    checkpoint_file = (
        Path(save_path)
        if save_path
        else CHECKPOINT_DIR / f"ddqn_level{level}.pt"
    )
    agent.save(checkpoint_file)
    print(f"--> Checkpoint saved to: {checkpoint_file}")

    # Generate 3-panel Plot
    figure_file = (
        Path(plot_path)
        if plot_path
        else PLOT_DIR / f"ddqn_level{level}_curve.png"
    )
    generate_dqn_plot(history, level, figure_file)
    print(f"--> Convergence plot saved to: {figure_file}")

    # Final 100-episode greedy evaluation
    evaluate_dqn(agent, level=level, eval_episodes=100, seed=seed + 99999)

    return agent, history


def generate_dqn_plot(
    history: Dict[str, List[float]], level: int, save_path: Path
) -> None:
    """Generates 3-panel Matplotlib training curve."""
    rewards = np.array(history["rewards"])
    success = np.array(history["success"]) * 100.0
    losses = np.array(history["loss"])
    episodes = np.arange(1, len(rewards) + 1)

    window = 50
    reward_ma = np.convolve(rewards, np.ones(window) / window, mode="valid")
    success_ma = np.convolve(success, np.ones(window) / window, mode="valid")
    loss_ma = np.convolve(losses, np.ones(window) / window, mode="valid")
    ma_episodes = np.arange(window, len(rewards) + 1)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    # Panel 1: Return
    ax1.plot(episodes, rewards, color="#94a3b8", alpha=0.3, label="Raw Return")
    if len(reward_ma) > 0:
        ax1.plot(ma_episodes, reward_ma, color="#2563eb", linewidth=2.0, label="50-Ep Moving Avg")
    ax1.set_ylabel("Episodic Return", fontsize=11, fontweight="bold")
    ax1.set_title(f"Double DQN Training Curves — Level {level}", fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Panel 2: Rolling Success Rate
    ax2.plot(episodes, success, color="#cbd5e1", alpha=0.25, label="Raw Success")
    if len(success_ma) > 0:
        ax2.plot(ma_episodes, success_ma, color="#16a34a", linewidth=2.0, label="50-Ep Success Rate (%)")
    ax2.set_ylabel("Success Rate (%)", fontsize=11, fontweight="bold")
    ax2.set_ylim(-5, 105)
    ax2.legend(loc="lower right")
    ax2.grid(True, linestyle="--", alpha=0.6)

    # Panel 3: Huber Loss
    ax3.plot(episodes, losses, color="#fca5a5", alpha=0.35, label="Mean Step Loss")
    if len(loss_ma) > 0:
        ax3.plot(ma_episodes, loss_ma, color="#dc2626", linewidth=1.8, label="50-Ep Loss MA")
    ax3.set_xlabel("Episode", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Huber Loss", fontsize=11, fontweight="bold")
    ax3.legend(loc="upper right")
    ax3.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()


def evaluate_dqn(
    agent: DDQNAgent, level: int = 2, eval_episodes: int = 100, seed: int = 50000
) -> Dict[str, float]:
    """100-episode greedy evaluation."""
    env = WarehouseEnv(level=level)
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

    print("\n--- Final DDQN Greedy Evaluation Summary (100 Episodes) ---")
    print(f"Level: {level}")
    print(f"Success Rate:   {success_rate:6.2f}%")
    print(f"Avg Steps:      {avg_steps:6.2f}")
    print(f"Avg Collisions: {avg_collisions:6.2f}")
    print("----------------------------------------------------------\n")

    return {
        "success_rate": success_rate,
        "avg_steps": avg_steps,
        "avg_collisions": avg_collisions,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Double DQN on AWI Warehouse")
    parser.add_argument("--level", type=int, default=2, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--pretrained", type=str, default=None)
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--plot-path", type=str, default=None)
    args = parser.parse_args()

    train_dqn(
        level=args.level,
        episodes=args.episodes,
        seed=args.seed,
        pretrained=args.pretrained,
        save_path=args.save_path,
        plot_path=args.plot_path,
    )


if __name__ == "__main__":
    main()
