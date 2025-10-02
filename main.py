# main.py
import pandas as pd
from fl.client import FLClient
from fl.models import VehicleMLP
from fl.fl_utils import fedavg
from fuzzy_logic.fuzzy_utils import compute_scores_for_df
from drl.environment import FLEnvironment
from drl.drl_agent import DQNAgent
import torch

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
agent = DQNAgent(state_dim=len(df), action_dim=len(df), epsilon=0)  # deterministic

# Optionally load pre-trained weights
if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

if True:  # change to your condition if you have saved model
    try:
        agent.model.load_state_dict(torch.load("drl_agent.pth", map_location=device))
        agent.model.eval()  # deterministic
        print("Loaded trained DRL agent weights.")
    except:
        print("No pre-trained DRL agent found, training from scratch.")

# ---------------------------
# Training / FL rounds
# ---------------------------
num_rounds = 5
for round_idx in range(num_rounds):
    print(f"\n--- FL Round {round_idx+1} ---")
    
    # Reset environment
    state = env.reset()
    
    # ---------------------------
    # Deterministic DRL selection
    # ---------------------------
    selected_indices = []
    with torch.no_grad():
        state_tensor = torch.tensor(state, dtype=torch.float32)
        q_values = agent.model(state_tensor)
        # Top N indices by Q-values
        top_indices = torch.topk(q_values, k=env.num_selected)[1].tolist()
        selected_indices = top_indices

    selected_vehicles = [vehicle_ids[i] for i in selected_indices]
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
    _, reward, done, info = env.step(selected_indices)
    # Only remember if you plan to continue training
    # agent.remember(state, selected_indices, reward, state, done)
    # agent.replay(batch_size=16)
    # agent.update_target()
    print(f"Round Reward: {reward:.3f}")

# ---------------------------
# Final deterministic selection after training
# ---------------------------
final_state = env.reset()
with torch.no_grad():
    final_q = agent.model(torch.tensor(final_state, dtype=torch.float32))
    final_indices = torch.topk(final_q, k=env.num_selected)[1].tolist()

final_selected_vehicles = [vehicle_ids[i] for i in final_indices]
print("\nFinal Selected Vehicles by DRL Agent (deterministic):", final_selected_vehicles)
