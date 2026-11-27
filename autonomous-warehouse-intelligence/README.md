# Autonomous Warehouse Intelligence (AWI)

> **LLM-Free Autonomous Mobile Robot (AMR) Navigation using Classical Search, Tabular Q-Learning, Double DQN, and Predictive Hybrid Arbitration**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20Accelerated-EE4C2C.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v1.0.0-darkgreen.svg)](https://gymnasium.farama.org/)
[![Pygame Visualizer](https://img.shields.io/badge/Pygame-2.6.1-yellow.svg)](https://www.pygame.org/)
[![Streamlit Studio](https://img.shields.io/badge/Streamlit-Ablation%20Studio-FF4B4B.svg)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75.svg)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

---

## 1. Overview & Engineering Motivation

Modern automated fulfillment centers demand collision-free routing of high-density Autonomous Mobile Robots (AMRs) operating at sub-millisecond control frequencies. While Large Language Models (LLMs) and Vision-Language-Action (VLA) agents demonstrate impressive semantic task reasoning, their **200–800 ms inference latencies**, **non-deterministic stochastic outputs**, and **heavy compute overhead** make them hazardous for closed-loop dynamic collision avoidance in narrow warehouse aisles.

**Autonomous Warehouse Intelligence (AWI)** implements a high-throughput, deterministic, and sample-efficient cyber-physical robotic navigation stack that achieves **sub-millisecond (< 0.7 ms/step)** decision latency under:
- **$7 \times 7$ Fog-of-War (FoW) Partial Observability**: Realistic localized LiDAR/depth perception without global ground-truth obstacle visibility.
- **Dynamic Worker Traffic**: Autonomous patrolling obstacles executing stateful heading reversals upon collision.
- **Stochastic Wheel Slip (5%)**: Realistic physical wheel actuation noise and drift in high-traffic corridors.
- **5-Level Progressive Curriculum**: Scaling from $10 \times 10$ static rooms up to $30 \times 30$ multi-aisle industrial layouts with tight pinch points and blind intersections.

---

## 2. System Architecture

AWI solves the classical tradeoff between **global path optimality** (A*) and **dynamic reactive avoidance** (Double DQN) using a predictive arbitration engine:

```
                          ┌───────────────────────────────────────────────┐
                          │               WarehouseEnv                     │
                          │   (Levels 1–5 | Fog-of-War | Dynamic Workers) │
                          └──────────────────────┬────────────────────────┘
                                                 │
                                     Observation │ R^54 (Vectorized)
                                                 ▼
                          ┌───────────────────────────────────────────────┐
                          │          Fog-of-War Perception Engine         │
                          │   • 7x7 Local Grid Slice (flattened: 49)      │
                          │   • Normalized Goal Vector (dx, dy)           │
                          │   • Heading Direction (vx, vy)                │
                          │   • Package State (has_package: 0/1)          │
                          └──────────────┬──────────────────┬─────────────┘
                                         │                  │
                         Local Perception│                  │ Global Perceived
                                         ▼                  ▼ Map
             ┌───────────────────────────────┐   ┌───────────────────────────────┐
             │       Double DQN Policy       │   │        A* Macro-Planner       │
             │   (LayerNorm + AdamW + CUDA)  │   │  (Manhattan Heuristic Route)  │
             └───────────────┬───────────────┘   └──────────────┬────────────────┘
                             │                                  │
                 Reactive Q  │                                  │ Macro Waypoint
                 Action (0..4)                                  │ Action (0..4)
                             │                                  │
                             ▼                                  ▼
             ┌───────────────────────────────────────────────────────────────────┐
             │            Predictive Hybrid Arbitration Engine                   │
             │   1. Compute Global A* Waypoint Path                              │
             │   2. Extrapolate Dynamic Worker Next-Positions: p' = p + v        │
             │   3. Detect Path Intersections within Hazard Radius (r <= 3)      │
             │   4. IF Hazard Detected: Override Control -> DDQN Reactive Policy │
             │      ELSE: Follow Optimal A* Global Corridor Route                │
             └─────────────────────────────────┬─────────────────────────────────┘
                                               │
                                 Arbitrated    │ Action: {UP, DOWN, LEFT, RIGHT, WAIT}
                                 Control Step  │
                                               ▼
                          ┌───────────────────────────────────────────────┐
                          │               Action Execution                │
                          │   (5% Wheel Slip Dynamics | Collision Check)  │
                          └───────────────────────────────────────────────┘
```

---

## 3. MDP Formulation & Reward Design

The navigation task is formalized as a Markov Decision Process $\langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$:

### State Space ($\mathcal{S} \subset \mathbb{R}^{54}$)
The 54-dimensional continuous observation vector consists of:
1. **$7 \times 7$ Flattened Local Sensor Grid (49 values)**: Local occupancy grid centered at the AMR ($r \pm 3, c \pm 3$) encoding Empty (`0.0`), Wall (`0.25`), Dynamic Worker (`0.50`), Package (`0.75`), and Delivery Station (`1.00`). Cells outside the arena boundary are padded as Wall (`0.25`).
2. **Normalized Relative Target Vector (2 values)**: $(\Delta r / N, \Delta c / N)$ pointing to Package (if uncollected) or Delivery Station (if collected).
3. **Current AMR Velocity/Heading (2 values)**: $(\Delta r_{\text{last}}, \Delta c_{\text{last}}) \in \{-1, 0, 1\}^2$.
4. **Cargo Possession Indicator (1 value)**: `1.0` if AMR is carrying package, else `0.0`.

### Action Space ($\mathcal{A}$)
Discrete 5-action set: $\mathcal{A} = \{0: \text{UP}, 1: \text{DOWN}, 2: \text{LEFT}, 3: \text{RIGHT}, 4: \text{WAIT}\}$.

### Reward Shaping Function ($\mathcal{R}$)
To accelerate reinforcement learning while preventing policy cycles, AWI employs **Potential-Based Reward Shaping (PBRS)**:

$$\Phi(s) = -\frac{\|\mathbf{p}_{\text{robot}} - \mathbf{p}_{\text{target}}\|_1}{N}$$

$$F(s, a, s') = \gamma \Phi(s') - \Phi(s)$$

| Transition Event | Immediate Reward ($r_t$) | Description |
| :--- | :---: | :--- |
| **Package Pickup** | `+100.0` | Successfully navigated to package cell and loaded cargo |
| **Delivery Success** | `+200.0` | Reached delivery terminal with cargo (terminates episode) |
| **Wall / Shelf Collision** | `-10.0` | Attempted movement into static shelf geometry |
| **Dynamic Worker Collision**| `-25.0` | Impacted autonomous moving warehouse worker |
| **Living Time Penalty** | `-0.2` | Per-step penalty encouraging time-optimal trajectories |
| **Progress Shaping** | $F(s, a, s')$ | Potential-based distance delta toward active target |

---

## 4. Agent Lineup & Hybrid Arbitration

AWI benchmarks four distinct architectural paradigms:

1. **A\* Classical Search Baseline**:
   - Computes shortest Manhattan path over perceived static geometry.
   - Fast and globally optimal in static environments, but prone to deadlocks or collisions when dynamic workers enter blind intersections.
2. **Tabular Q-Learning**:
   - Discretized spatial hash table ($r, c, \text{has\_pkg}, \text{hazard\_flag}$).
   - Low memory footprint, but suffers from state-space explosion and zero out-of-distribution generalization in larger grids.
3. **Double Deep Q-Network (DDQN)**:
   - Deep Q-Network featuring **LayerNorm**, **Circular Replay Buffer (50k transitions)**, **Target Network Polyak updates**, and **CUDA hardware acceleration**.
   - Solves local reactive obstacle avoidance, but prone to wandering and suboptimal loops in vast $30 \times 30$ static corridors.
4. **Predictive Hybrid A\* + DDQN Engine**:
   - **Macro-Scale**: A\* dictates global topological corridor routing toward the package/delivery destination.
   - **Micro-Scale Hazard Detection**: At each time-step $t$, extrapolates all dynamic workers' next positions $\mathbf{p}'_i = \mathbf{p}_i + \mathbf{v}_i$. If any worker occupies the AMR's planned trajectory within Manhattan distance $r \le 3$, local control switches to the **DDQN policy**.
   - **Return-to-Route**: As soon as the dynamic hazard clears, control seamlessly reverts back to A\* macro-navigation.

---

## 5. Quantitative Benchmark Results

All four agents were evaluated under **strict seed-locked conditions** across 100 evaluation episodes per curriculum level (2,000 total episodes). Every metric below is extracted directly from the verified evaluation artifact [`experiments/results/benchmark_summary.csv`](experiments/results/benchmark_summary.csv):

| Level | Grid Size | Dynamic Workers | Agent Policy | Success Rate (%) | Avg Steps (Success) | Avg Collisions | Avg Return | Latency (ms/step) |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | $10 \times 10$ | 0 | **A\*** | **100.0%** | 13.1 | **0.00** | +131.10 | 0.12 ms |
| 1 | $10 \times 10$ | 0 | **Tabular Q-Learning** | 88.0% | 12.8 | 0.00 | +80.80 | 0.05 ms |
| 1 | $10 \times 10$ | 0 | **Double DQN** | 5.0% | 10.0 | 0.00 | -513.52 | 1.22 ms |
| 1 | $10 \times 10$ | 0 | **Hybrid (A\* + DDQN)** | **100.0%** | 13.1 | **0.00** | +131.10 | 0.13 ms |
| **2** | $15 \times 15$ | 0 | **A\*** | **100.0%** | 22.3 | **0.00** | +139.45 | 0.11 ms |
| 2 | $15 \times 15$ | 0 | **Tabular Q-Learning** | 58.0% | 24.0 | 4.53 | -143.18 | 0.06 ms |
| 2 | $15 \times 15$ | 0 | **Double DQN** | 79.0% | 22.9 | 0.00 | +33.44 | 1.50 ms |
| 2 | $15 \times 15$ | 0 | **Hybrid (A\* + DDQN)** | **100.0%** | 22.3 | **0.00** | +139.45 | 0.12 ms |
| **3** | $20 \times 20$ | 0 (5% Slip) | **A\*** | **98.0%** | 33.2 | **0.00** | +122.21 | 0.26 ms |
| 3 | $20 \times 20$ | 0 (5% Slip) | **Tabular Q-Learning** | 26.0% | 34.5 | 35.04 | -590.47 | 0.08 ms |
| 3 | $20 \times 20$ | 0 (5% Slip) | **Double DQN** | 20.0% | 28.1 | 9.07 | -340.45 | 2.01 ms |
| 3 | $20 \times 20$ | 0 (5% Slip) | **Hybrid (A\* + DDQN)** | **98.0%** | 33.2 | **0.00** | +131.63 | 0.33 ms |
| **4** | $20 \times 20$ | 4 Workers | **A\*** | 97.0% | 40.7 | **0.00** | +107.54 | 0.23 ms |
| 4 | $20 \times 20$ | 4 Workers | **Tabular Q-Learning** | 33.0% | 60.2 | 36.28 | -557.61 | 0.06 ms |
| 4 | $20 \times 20$ | 4 Workers | **Double DQN** | 38.0% | 77.8 | 3.20 | -201.71 | 1.41 ms |
| 4 | $20 \times 20$ | 4 Workers | **Hybrid (A\* + DDQN)** | **96.0%** | 43.7 | 0.37 | +103.34 | 0.67 ms |
| **5** | $30 \times 30$ | 8 Workers | **A\*** | **100.0%** | 54.7 | **0.00** | +146.26 | 0.29 ms |
| 5 | $30 \times 30$ | 8 Workers | **Tabular Q-Learning** | 27.0% | 65.6 | 40.72 | -606.92 | 0.06 ms |
| 5 | $30 \times 30$ | 8 Workers | **Double DQN** | 26.0% | 110.3 | 7.82 | -297.02 | 1.21 ms |
| 5 | $30 \times 30$ | 8 Workers | **Hybrid (A\* + DDQN)** | **97.0%** | 56.1 | 0.60 | +121.81 | 0.64 ms |

### Benchmark Visualization
![Agent Benchmark Comparison](experiments/plots/agent_comparison.png)

### Key Takeaways:
1. **Hybrid Robustness**: The Hybrid A*+DDQN agent maintains **96–100% success across all 5 levels**, combining the shortest path efficiency of A* with the neural reactive evasion of DDQN.
2. **Sub-Millisecond Inference**: Hybrid decision latency stays between **0.12 ms and 0.67 ms/step**, easily satisfying real-time robotic requirements (> 1,000 Hz control loop capability).
3. **Curriculum Scaling Failure in Pure Tabular Q-Learning**: Tabular methods drop from 88% (Level 1) to 27% (Level 5) due to state sparsity, suffering over 40 collisions per episode in dense traffic.

---

## 6. Quickstart & Usage Commands

### Installation
```bash
# Clone the repository
git clone https://github.com/<USERNAME>/autonomous-warehouse-intelligence.git
cd autonomous-warehouse-intelligence

# Install dependencies
pip install -r requirements.txt
```

### Run Verification & Unit Tests
```bash
# Execute the full pytest test suite
python -m pytest -v tests/
```

### Train Reinforcement Learning Agents
```bash
# Train Tabular Q-Learning agent on Level 2
python training/train_qlearning.py --level 2 --episodes 1500

# Train Double DQN agent on Level 4 with CUDA acceleration
python training/train_dqn.py --level 4 --episodes 1000 --batch-size 64
```

### Run Seed-Locked Quantitative Evaluation
```bash
# Run 100 seed-locked evaluation episodes across all 5 levels
python training/evaluate.py --levels 1 2 3 4 5 --episodes 100 --base-seed 1000
```

### Launch Interactive Pygame Command Center
Experience the live 60 FPS cyber-industrial AMR simulator with breadcrumb path trails and FoW sensor cones:
```bash
# Level 4 with Hybrid A* + DDQN policy
python visualization/pygame_simulator.py --level 4 --agent hybrid --fps 10

# Level 5 with Double DQN policy
python visualization/pygame_simulator.py --level 5 --agent dqn --fps 15
```

### Launch Streamlit Explainability Studio
Launch the browser-based multi-agent ablation studio featuring side-by-side synchronized evaluation, dynamic Q-value advantage bars, and live playback controls:
```bash
streamlit run visualization/dashboard.py
```

---

## 7. Repository Structure

```
autonomous-warehouse-intelligence/
├── agents/
│   ├── __init__.py
│   ├── astar_agent.py          # Classical A* heuristic search agent
│   ├── dqn_agent.py            # Deep Q-Network & Double DQN with LayerNorm
│   ├── hybrid_agent.py         # Predictive A* + DDQN path-intersection arbitration
│   └── qlearning_agent.py      # Tabular Q-learning with spatial hashing
├── environment/
│   ├── __init__.py
│   └── warehouse.py            # Gymnasium WarehouseEnv (FoW, Slip, Dynamic Workers)
├── experiments/
│   ├── checkpoints/            # Pretrained model weights (*.pt, *.pkl)
│   ├── plots/                  # Benchmark comparison plots (*.png)
│   └── results/                # Evaluation logs (benchmark_summary.csv, raw_episodes.csv)
├── planning/
│   ├── __init__.py
│   └── astar.py                # Grid A* search implementation
├── tests/
│   ├── test_astar.py           # A* unit tests
│   ├── test_dashboard.py       # Streamlit helper & Plotly rendering tests
│   ├── test_dqn.py             # DDQN architecture & tensor tests
│   ├── test_evaluate.py        # Seed-locked benchmark evaluation tests
│   ├── test_hybrid.py          # Predictive arbitration logic tests
│   ├── test_qlearning.py       # Tabular Q-learning tests
│   └── test_warehouse.py       # Environment dynamics, FoW & slip tests
├── training/
│   ├── __init__.py
│   ├── config.py               # Hyperparameters and arbitration constants
│   ├── evaluate.py             # Evaluation engine & comparison plotter
│   ├── train_dqn.py            # PyTorch DDQN training pipeline
│   └── train_qlearning.py      # Tabular Q-learning training loop
├── visualization/
│   ├── __init__.py
│   ├── dashboard.py            # Streamlit multi-agent explainability studio
│   └── pygame_simulator.py     # Live 2D Pygame robotic simulation
├── .gitignore                  # Git exclude rules for cache/environments
├── LICENSE                     # MIT License
├── README.md                   # System documentation & benchmark report
└── requirements.txt            # Python dependencies
```

---

## 8. License & Attribution

This project is open-source under the [MIT License](LICENSE). Developed for autonomous mobile robotics research, real-time reinforcement learning benchmarking, and explainable cyber-physical system design.
