#fl/client.py
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from .models import VehicleMLP  # <-- relative import, fixed

class FLClient:
    def __init__(self, vehicle_id, data_path="data/vehicle_data.csv"):
        self.vehicle_id = vehicle_id
        self.model = VehicleMLP()
        self.data = pd.read_csv(data_path)
        self.local_data = self.data[self.data['vehicle_id'] == vehicle_id]

    def train(self, epochs=5):
        # Prepare features and dummy labels
        X = self.local_data[['speed','location_x','location_y','connectivity','computation_power']].values
        y = (self.local_data['sensor_data'] > 0.5).astype(int).values  # dummy label

        X = torch.tensor(X, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.long)

        optimizer = optim.Adam(self.model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = self.model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

        return self.model.state_dict()
