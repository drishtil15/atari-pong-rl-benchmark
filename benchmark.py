import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import gymnasium as gym
import ale_py

from stable_baselines3 import PPO, DQN
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack


gym.register_envs(ale_py)

def make_env():
    env = gym.make("ALE/Pong-v5")
    env = AtariWrapper(env)
    return env

env = DummyVecEnv([make_env])
env = VecFrameStack(env, n_stack=4)

ppo_model = PPO.load("ppo-PongNoFrameskip-v4.zip")

dqn_model = DQN.load(
    "dqn-PongNoFrameskip-v4.zip",
    custom_objects={
        "optimize_memory_usage": False,
        "handle_timeout_termination": False
    }
)

EPISODES = 50

def evaluate_agent(model, name):

    rewards = []
    steps_list = []
    reward_per_step = []

    for episode in range(EPISODES):

        obs = env.reset()
        done = False
        total_reward = 0
        steps = 0

        while not done:

            action, _ = model.predict(obs, deterministic=True)

            obs, reward, done, info = env.step(action)

            total_reward += reward[0]
            steps += 1
            done = done[0]

        rewards.append(total_reward)
        steps_list.append(steps)
        reward_per_step.append(total_reward / steps)

        print(f"{name} Episode {episode+1} Reward:", total_reward)

    rewards = np.array(rewards)
    steps_list = np.array(steps_list)
    reward_per_step = np.array(reward_per_step)

    metrics = {
        "Average Reward": np.mean(rewards),
        "Cumulative Reward": np.sum(rewards),
        "Reward Variance": np.var(rewards),
        "Reward Std Dev": np.std(rewards),
        "Max Reward": np.max(rewards),
        "Min Reward": np.min(rewards),
        "Average Episode Length": np.mean(steps_list),
        "Reward per Step": np.mean(reward_per_step),
        "Reward Trend": np.polyfit(range(len(rewards)), rewards, 1)[0],
        "Stability Score": 1/(np.std(rewards)+1e-5)
    }

    return rewards, steps_list, metrics


print("\nEvaluating PPO Agent")
ppo_rewards, ppo_steps, ppo_metrics = evaluate_agent(ppo_model,"PPO")

print("\nEvaluating DQN Agent")
dqn_rewards, dqn_steps, dqn_metrics = evaluate_agent(dqn_model,"DQN")

# Create Benchmark Table
benchmark_table = pd.DataFrame(
    [ppo_metrics, dqn_metrics],
    index=["PPO", "DQN"]
)

print("\nBenchmark Comparison\n")
print(benchmark_table)


benchmark_table.plot(kind="bar", figsize=(12,6))

plt.title("RL Agent Benchmark Comparison")
plt.ylabel("Metric Value")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()



plt.figure()
plt.plot(ppo_rewards,label="PPO")
plt.plot(dqn_rewards,label="DQN")

plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("Agent Reward Comparison")
plt.legend()
plt.show()



plt.figure()
plt.plot(ppo_steps,label="PPO Episode Length")
plt.plot(dqn_steps,label="DQN Episode Length")

plt.xlabel("Episode")
plt.ylabel("Steps")
plt.title("Episode Length Comparison")
plt.legend()
plt.show()



plt.figure()
plt.hist(ppo_rewards,alpha=0.6,label="PPO")
plt.hist(dqn_rewards,alpha=0.6,label="DQN")

plt.xlabel("Reward")
plt.ylabel("Frequency")
plt.title("Reward Distribution")
plt.legend()
plt.show()


print("\nBenchmark Behaviour Analysis\n")

if ppo_metrics["Cumulative Reward"] > dqn_metrics["Cumulative Reward"]:
    print("PPO shows stronger cumulative reward optimisation.")

if dqn_metrics["Reward per Step"] > ppo_metrics["Reward per Step"]:
    print("DQN shows stronger immediate reward sensitivity.")

if ppo_metrics["Reward Variance"] < dqn_metrics["Reward Variance"]:
    print("PPO demonstrates more stable learning behaviour.")

print("\nTask Type Analysis:")
print("The Pong environment represents an episodic reinforcement learning task.")

print("\nReward Strategy Analysis:")
print("PPO primarily optimises cumulative reward through policy gradient updates.")
print("DQN focuses on immediate reward estimation using Q-value maximisation.")

print("\nExploration Behaviour:")
print("Policy gradient methods optimise long-term expected returns.")
print("Value-based methods react more strongly to short-term reward signals.")