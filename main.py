# main.py
import pandas as pd
from fl.client import FLClient
from fl.models import VehicleMLP
from fl.fl_utils import fedavg
from fuzzy_logic.fuzzy_utils import compute_scores_for_df
from drl.environment import FLEnvironment
from drl.drl_agent import DQNAgent

# ---------------------------
# Load vehicle dataset
# ---------------------------
df = pd.read_csv("data/vehicle_data.csv")
df = compute_scores_for_df(df)
vehicle_ids = df['vehicle_id'].tolist()

# ---------------------------
# Initialize DRL environment and agent
# ---------------------------
env = FLEnvironment(df, num_selected=3)  # select 3 vehicles per round
agent = DQNAgent(state_dim=len(df), action_dim=len(df), epsilon=1.0)

# ---------------------------
# Training FL rounds with DRL client selection
# ---------------------------
num_rounds = 5
for round_idx in range(num_rounds):
    print(f"\n--- FL Round {round_idx+1} ---")
    
    # Reset environment
    state = env.reset()
    
    # DRL agent selects vehicles
    action_indices = agent.act(state)[:env.num_selected]  # select top N actions
    selected_vehicles = [vehicle_ids[i] for i in action_indices]
    print(f"Selected Vehicles: {selected_vehicles}")
    
    # Train selected clients
    local_weights = []
    for vid in selected_vehicles:
        client = FLClient(vid)
        w = client.train(epochs=5)
        local_weights.append(w)
    
    # Aggregate global model
    global_weights = fedavg(local_weights)
    global_model = VehicleMLP()
    global_model.load_state_dict(global_weights)
    print("Global model updated.")
    
    # Compute reward for DRL
    _, reward, done, info = env.step(action_indices)
    agent.remember(state, action_indices, reward, state, done)
    agent.replay(batch_size=16)
    agent.update_target()
    print(f"Round Reward: {reward:.3f}")
