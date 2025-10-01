# generate_vehicle_data.py

import pandas as pd
import numpy as np

# ---------------------------
# Parameters
# ---------------------------
num_vehicles = 1500  # number of vehicles to generate
np.random.seed(42)  # for reproducibility

# ---------------------------
# Generate vehicle IDs
# ---------------------------
vehicle_ids = [f'TN{np.random.randint(10,99)}AT{np.random.randint(1000,9999)}' for _ in range(num_vehicles)]

# ---------------------------
# Generate features
# ---------------------------
vehicle_data = {
    'vehicle_id': vehicle_ids,
    'speed': np.random.uniform(0, 100, num_vehicles),          # km/h
    'location_x': np.random.uniform(0, 100, num_vehicles),     # X coordinate
    'location_y': np.random.uniform(0, 100, num_vehicles),     # Y coordinate
    'connectivity': np.random.uniform(0, 1, num_vehicles),     # 0-1
    'computation_power': np.random.uniform(0, 1, num_vehicles),# 0-1
    'sensor_data': np.random.uniform(0, 1, num_vehicles)       # 0-1
}

df = pd.DataFrame(vehicle_data)

# ---------------------------
# Optional: Add fuzzy scores
# ---------------------------
# If you want to precompute fuzzy scores for testing, you can uncomment this
# from fuzzy_logic.fuzzy_utils import compute_scores_for_df
# df = compute_scores_for_df(df)

# ---------------------------
# Save to CSV
# ---------------------------
df.to_csv("data/vehicle_data.csv", index=False)
print(f"Synthetic dataset with {num_vehicles} vehicles saved to 'data/vehicle_data.csv'")
print(df.head())
