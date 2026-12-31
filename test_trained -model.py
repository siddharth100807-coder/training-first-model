import gymnasium as gym
from stable_baselines3 import PPO
import time

# Load the trained model
model = PPO.load("lander_ppo_model_v2")

# Create environment with graphical display
env = gym.make("LunarLander-v3",
               render_mode="human")

# Start the simulation
state, info = env.reset()

total_reward = 0

while True:

    # AI selects an action
    action, _ = model.predict(
        state, deterministic=True
    )

    # Execute the action
    state, reward, terminated, truncated, info = env.step(action)

    total_reward += reward

    time.sleep(0.02)

    # Check whether the episode has ended
    if terminated or truncated:

        print("Episode Reward:", total_reward)

        total_reward = 0

        state, info = env.reset()

env.close()