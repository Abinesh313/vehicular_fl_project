# fl/server.py

import torch
import pandas as pd
from .client import FLClient          # <-- relative import
from .models import VehicleMLP        # <-- relative import
from .fl_utils import fedavg          # <-- relative import
from fuzzy_logic.fuzzy_utils import compute_scores_for_df  # <-- relative import from package

if __name__ == "__main__":
    # ---------------------------
    # Step 1: Define Vehicles
    # ---------------------------
    vehicle_ids = ['TN30AT0978','TN30AT1122','TN30AT3344','TN30AT5566','TN30AT7788']

    # ---------------------------
    # Step 2: Each client trains locally
    # ---------------------------
    local_weights = []
    for vid in vehicle_ids:
        client = FLClient(vid)
        print(f"Training local model for {vid}...")
        w = client.train(epochs=5)
        local_weights.append(w)

    # ---------------------------
    # Step 3: Aggregate models
    # ---------------------------
    global_weights = fedavg(local_weights)

    # Load aggregated weights into a global model
    global_model = VehicleMLP()
    global_model.load_state_dict(global_weights)

    print("Global model aggregated successfully!")

    # ---------------------------
    # Step 4: Compute Fuzzy Suitability Scores
    # ---------------------------
    vehicle_df = pd.read_csv("data/vehicle_data.csv")
    vehicle_df = compute_scores_for_df(vehicle_df)

    print("\nVehicle Suitability Scores:")
    print(vehicle_df[['vehicle_id', 'fuzzy_score']])
