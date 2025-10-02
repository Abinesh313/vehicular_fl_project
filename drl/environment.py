import numpy as np
import pandas as pd
import torch
from fuzzy_logic.fuzzy_utils import compute_scores_for_df
from fl.models import evaluate_model, VehicleMLP

class FLEnvironment:
    """
    Environment for DRL agent to select vehicles for FL rounds.
    State: Vehicle fuzzy scores
    Action: Select a subset of vehicles
    Reward: Improvement in global accuracy + weighted by fuzzy scores
    """
    def __init__(self, vehicle_df, num_selected=3, test_split=0.2):
        self.vehicle_df = compute_scores_for_df(vehicle_df)
        self.num_vehicles = len(vehicle_df)
        self.num_selected = num_selected
        self.state = self.vehicle_df['fuzzy_score'].values
        self.current_step = 0

        # Train/Test split for evaluation
        split_idx = int(len(self.vehicle_df) * (1 - test_split))
        self.train_df = self.vehicle_df.iloc[:split_idx]
        self.test_df = self.vehicle_df.iloc[split_idx:]

        # Prepare tensors for test set
        self.feature_cols = ['speed','location_x','location_y','connectivity','computation_power']
        X_test = torch.tensor(self.test_df[self.feature_cols].values, dtype=torch.float32)
        y_test = (self.test_df['sensor_data'] > 0.5).astype(int).values
        y_test = torch.tensor(y_test, dtype=torch.long)

        self.test_X, self.test_y = X_test, y_test
        self.prev_accuracy = 0.0  # baseline

    def reset(self):
        self.current_step = 0
        self.state = self.vehicle_df['fuzzy_score'].values
        self.prev_accuracy = 0.0
        return self.state

    def step(self, action_indices, global_model):
        """
        action_indices: List of indices of selected vehicles
        global_model: aggregated model after training
        Returns: next_state, reward, done, info
        """
        # Evaluate accuracy of global model
        acc = evaluate_model(global_model, self.test_X, self.test_y)

        # Reward = accuracy improvement + avg fuzzy score
        acc_gain = acc - self.prev_accuracy
        fuzzy_bonus = self.vehicle_df.iloc[action_indices]['fuzzy_score'].mean()
        reward = acc_gain + 0.1 * fuzzy_bonus  # 0.1 weight to fuzzy scores

        # Update state
        self.prev_accuracy = acc
        self.current_step += 1
        done = self.current_step >= 1  # one-step per round
        next_state = self.state
        info = {
            'selected_vehicles': self.vehicle_df.iloc[action_indices]['vehicle_id'].tolist(),
            'accuracy': acc
        }

        return next_state, reward, done, info
