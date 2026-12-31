import gymnasium as gym
from stable_baselines3 import PPO

# Create a visible simulation
env = gym.make(
    "LunarLander-v3",
    render_mode="human"
)

# Load the trained model
model = PPO.load("lander_model")

obs, info = env.reset(seed=100)

done = False

while not done:

    action, _ = model.predict(
        obs,
        deterministic=True
    )

    obs, reward, terminated, truncated, info = env.step(action)

    done = terminated or truncated

env.close()