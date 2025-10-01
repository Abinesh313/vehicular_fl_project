# drl/drl_run.py

import sys
import os

# ---------------------------
# Ensure parent folder is in sys.path
# ---------------------------
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from drl.environment import FLEnvironment
from drl.drl_agent import DQNAgent

# ---------------------------
# Load dataset
# ---------------------------
df = pd.read_csv("data/vehicle_data.csv")

# ---------------------------
# Initialize environment & agent
# ---------------------------
num_selected = 3
env = FLEnvironment(df, num_selected=num_selected)
state_dim = len(df)  # number of vehicles = state dimension
action_dim = len(df)  # each vehicle can be selected/not-selected
agent = DQNAgent(state_dim=state_dim, action_dim=action_dim)

# ---------------------------
# Training parameters
# ---------------------------
num_episodes = 50
batch_size = 32

# Track total rewards
episode_rewards = []

for episode in range(1, num_episodes + 1):
    state = env.reset()
    done = False
    total_reward = 0

    while not done:
        # Choose actions (top-K vehicles)
        action_indices = agent.act(state)[:env.num_selected]

        # Take a step in the environment
        next_state, reward, done, info = env.step(action_indices)
        total_reward += reward

        # Remember experience
        agent.remember(state, action_indices, reward, next_state, done)

        # Update state
        state = next_state

        # Replay / learn
        agent.replay(batch_size)

    # Update target network periodically
    if episode % 5 == 0:
        agent.update_target()

    episode_rewards.append(total_reward)
    print(f"Episode {episode}/{num_episodes} - Total Reward: {total_reward:.3f} - Epsilon: {agent.epsilon:.3f}")

# ---------------------------
# Final selection example
# ---------------------------
state = env.reset()
final_selection = agent.act(state)[:num_selected]
selected_vehicles = df.iloc[final_selection]['vehicle_id'].tolist()
print("\nFinal Selected Vehicles by trained DRL agent:", selected_vehicles)
