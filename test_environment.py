import gymnasium as gym
import time

env = gym.make("LunarLander-v3", render_mode="human")

state, info = env.reset()

for i in range(500):
    action = env.action_space.sample()

    state, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        state, info = env.reset()

    time.sleep(0.02)

env.close()
import stable_baselines3

print(stable_baselines3.__version__)