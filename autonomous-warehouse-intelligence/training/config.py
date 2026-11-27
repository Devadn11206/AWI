"""
Centralized configuration and hyperparameters for Autonomous Warehouse Intelligence (AWI).
"""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = BASE_DIR / "experiments" / "checkpoints"
PLOT_DIR = BASE_DIR / "experiments" / "plots"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility
DEFAULT_SEED = 42

# Tabular Q-Learning Hyperparameters
ALPHA = 0.15
GAMMA = 0.98
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.996

EPISODES_LEVEL1 = 1500
EPISODES_LEVEL2 = 3000

# Double DQN (DDQN) Hyperparameters
DQN_LR = 1e-3
DQN_GAMMA = 0.99
DQN_BATCH_SIZE = 64
DQN_BUFFER_CAPACITY = 50_000
DQN_MIN_REPLAY_SIZE = 1_000
DQN_TARGET_SYNC_FREQ = 500  # gradient steps
DQN_EPS_START = 1.0
DQN_EPS_MIN = 0.05
DQN_EPS_DECAY = 0.997
DQN_GRAD_CLIP = 1.0

# Hybrid Arbitration Hyperparameters
HYBRID_HAZARD_RADIUS = 3

