# main.py
import pandas as pd
import torch
from fl.models import VehicleMLP
from fl.client import FLClient
from fl.fl_utils import fedavg, evaluate_model
from fuzzy_logic.fuzzy_utils import compute_scores_for_df

# ---------------------------
# Load dataset
# ---------------------------
df = pd.read_csv("data/vehicle_data.csv")
df = compute_scores_for_df(df)
vehicle_ids = df['vehicle_id'].tolist()

# ---------------------------
# Train local client models
# ---------------------------
local_weights = []
for vid in vehicle_ids:
    client = FLClient(vid)
    w = client.train(epochs=5)
    local_weights.append(w)
    print(f"Trained client model for {vid}")

# ---------------------------
# Aggregate global FL model
# ---------------------------
global_weights = fedavg(local_weights)
global_model = VehicleMLP()
global_model.load_state_dict(global_weights)

# ---------------------------
# Save the trained global model
# ---------------------------
torch.save(global_model.state_dict(), "global_model.pth")
print("Global FL model trained and saved as 'global_model.pth'")

# ---------------------------
# Optional: Evaluate global model on dataset
# ---------------------------
feature_cols = ['speed','location_x','location_y','connectivity','computation_power']
X = torch.tensor(df[feature_cols].values, dtype=torch.float32)
y = torch.tensor((df['sensor_data'] > 0.5).astype(int).values, dtype=torch.long)
accuracy = evaluate_model(global_model, X, y)
print(f"Global FL model accuracy: {accuracy:.3f}")
