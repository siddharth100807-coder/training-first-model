import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

# Create simulation environment
env = gym.make("LunarLander-v3")

# Monitor episode performance
env = Monitor(env)

# Create PPO model
model = PPO(
    "MlpPolicy",
    env,
    learning_rate=0.0003,
    verbose=1,
    tensorboard_log="./ppo_logs/"
)

# Train the model
model.learn(total_timesteps=500000)

# Save the improved model
model.save("lander_ppo_model_v2")

print("Training completed!")

env.close()