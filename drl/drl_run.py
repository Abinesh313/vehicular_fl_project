# drl/drl_train.py

import sys
import os
import pandas as pd
import torch
from drl.environment import FLEnvironment
from drl.drl_agent import DQNAgent
from fl.client import FLClient
from fl.models import VehicleMLP
from fl.fl_utils import fedavg, evaluate_model

# ---------------------------
# Ensure parent folder is in sys.path
# ---------------------------
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------
# Load dataset
# ---------------------------
df = pd.read_csv("data/vehicle_data.csv")
feature_cols = ['speed','location_x','location_y','connectivity','computation_power']
target_col = 'sensor_data'

# ---------------------------
# Initialize environment & DRL agent
# ---------------------------
num_selected = 3
env = FLEnvironment(df, num_selected=num_selected)
state_dim = len(df)
action_dim = len(df)
agent = DQNAgent(state_dim=state_dim, action_dim=action_dim, epsilon=1.0)

# ---------------------------
# Training parameters
# ---------------------------
num_episodes = 50
batch_size = 32
episode_rewards = []
episode_accuracy = []

for episode in range(1, num_episodes + 1):
    state = env.reset()
    done = False
    total_reward = 0

    while not done:
        # DRL selects vehicles
        action_indices = agent.act(state)[:env.num_selected]
        selected_vehicles = df.iloc[action_indices]['vehicle_id'].tolist()

        # Train local clients
        local_weights = []
        for vid in selected_vehicles:
            client = FLClient(vid)
            w = client.train(epochs=3)
            local_weights.append(w)

        # Aggregate global model
        global_weights = fedavg(local_weights)
        global_model = VehicleMLP()
        global_model.load_state_dict(global_weights)

        # Compute reward from environment
        next_state, reward, done, info = env.step(action_indices, global_model)
        total_reward += reward

        # Store experience and train agent
        agent.remember(state, action_indices, reward, next_state, done)
        state = next_state
        agent.replay(batch_size)

    # Update target network periodically
    if episode % 5 == 0:
        agent.update_target()

    # Evaluate global model accuracy on full dataset
    X = torch.tensor(df[feature_cols].values, dtype=torch.float32)
    y = torch.tensor((df[target_col] > 0.5).astype(int).values, dtype=torch.long)
    acc = evaluate_model(global_model, X, y)

    episode_rewards.append(total_reward)
    episode_accuracy.append(acc)

    print(f"Episode {episode}/{num_episodes} - Total Reward: {total_reward:.3f} - Global Accuracy: {acc:.3f} - Epsilon: {agent.epsilon:.3f}")

# ---------------------------
# Save trained DRL agent and global model
# ---------------------------
torch.save(agent.model.state_dict(), "drl_agent.pth")
torch.save(global_model.state_dict(), "global_model.pth")
print("Trained DRL agent saved as 'drl_agent.pth'")
print("Global FL model saved as 'global_model.pth'")

# ---------------------------
# Optional: final selection check
# ---------------------------
state = env.reset()
final_selection = agent.act(state)[:num_selected]
selected_vehicles = df.iloc[final_selection]['vehicle_id'].tolist()
print("Final Selected Vehicles by trained DRL agent:", selected_vehicles)
