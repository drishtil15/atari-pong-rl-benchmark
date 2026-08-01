# 🏓 Reinforcement Learning Pong Benchmark: PPO vs. DQN

A comparative evaluation and benchmarking suite for Reinforcement Learning (RL) agents on the **Atari Pong** environment (`ALE/Pong-v5`), contrasting **Proximal Policy Optimization (PPO)** against **Deep Q-Network (DQN)** models.

---

## 📌 Project Overview

This repository evaluates pre-trained PPO and DQN agents across 50 episodes in Atari Pong to analyze performance trade-offs between **Policy-Gradient (On-Policy)** and **Value-Based (Off-Policy)** RL methods.

### Key Highlights
- **Environment**: Atari Pong (`ALE/Pong-v5` with frame stacking of 4 frames).
- **Framework**: Built with `Gymnasium`, `ALE-Py`, and `Stable-Baselines3`.
- **Metrics Tracked**:
  - **Performance**: Average Reward, Cumulative Reward, Max/Min Rewards, Reward per Step.
  - **Stability & Dynamics**: Reward Variance, Standard Deviation, Stability Score ($1 / (\sigma_{\text{reward}} + 10^{-5})$), Average Episode Length, and Reward Trend line slopes.
- **Automated Visualizations**: Generates metrics summary tables, per-episode reward curves, episode length comparisons, and reward distribution histograms.

---

## 📁 Repository Structure

```text
├── benchmark.py                              # Main evaluation & benchmarking script
├── ppo-PongNoFrameskip-v4.zip                # Pre-trained PPO model checkpoint
├── dqn-PongNoFrameskip-v4.zip                # Pre-trained DQN model checkpoint
├── rl_pong_benchmark_presentation.pptx       # Presentation slides summarizing methodology & results
├── rl_benchmark_10_slide_presentation.pptx  # 10-slide presentation deck
├── requirements.txt                          # Python dependencies
└── README.md                                 # Project documentation
```

---

## ⚡ Quickstart

### 1. Prerequisites & Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/drishtil15/atari-pong-rl-benchmark.git
cd atari-pong-rl-benchmark

# (Optional) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On macOS/Linux

# Install required packages
pip install -r requirements.txt
```

### 2. Running the Benchmark

Execute the main script to evaluate both models over 50 episodes and generate visualization plots:

```bash
python benchmark.py
```

---

## 📊 Key Findings & Behavioral Analysis

| Metric | PPO | DQN |
|---|---|---|
| **Algorithm Class** | On-Policy Policy Gradient | Off-Policy Value-Based |
| **Reward Optimisation** | Stronger Cumulative Reward Optimization | High Immediate Reward Sensitivity |
| **Stability** | Lower variance across episodes (More stable) | Higher variance (More reactive) |
| **Learning Behaviour** | Optimises long-term expected returns | Maximises short-term Q-value estimates |

---

## 🛠️ Tech Stack

- **Python 3.9+**
- **Gymnasium & ALE-Py** (Atari Arcade Learning Environment)
- **Stable-Baselines3** (PPO & DQN implementations)
- **Pandas, NumPy, Matplotlib** (Data analysis & plotting)

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
