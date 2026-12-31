import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

# Create the simulation environment
env = gym.make("LunarLander-v3")

# Monitor training performance
env = Monitor(env)

# Create the PPO model
model = PPO(
    "MlpPolicy",
    env,
    verbose=1
)

# Train the model
model.learn(total_timesteps=100000)

# Save the trained model
model.save("lander_ppo_model")

print("Training completed successfully!")

# Close environment
env.close()