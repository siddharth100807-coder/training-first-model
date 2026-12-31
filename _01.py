import gymnasium as gym
from stable_baselines3 import PPO

# Create the simulation environment
env = gym.make("LunarLander-v3")

# Create the reinforcement learning model
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    seed=42
)

# Start training
model.learn(total_timesteps=100000)

# Save the trained model
model.save("lander_model")

print("Training completed!")

env.close()