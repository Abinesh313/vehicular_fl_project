# drl/environment.py

import numpy as np
import pandas as pd
from fuzzy_logic.fuzzy_utils import compute_scores_for_df

class FLEnvironment:
    """
    Environment for DRL agent to select vehicles for FL rounds.
    State: Vehicle fuzzy scores + optional metadata
    Action: Select a subset of vehicles
    Reward: FL accuracy improvement weighted by suitability
    """
    def __init__(self, vehicle_df, num_selected=3):
        self.vehicle_df = compute_scores_for_df(vehicle_df)
        self.num_vehicles = len(vehicle_df)
        self.num_selected = num_selected
        self.state = self.vehicle_df['fuzzy_score'].values
        self.current_step = 0

    def reset(self):
        self.current_step = 0
        self.state = self.vehicle_df['fuzzy_score'].values
        return self.state

    def step(self, action_indices):
        """
        action_indices: List of indices of selected vehicles
        Returns: next_state, reward, done, info
        """
        # Compute reward as sum of fuzzy scores of selected vehicles
        reward = self.vehicle_df.iloc[action_indices]['fuzzy_score'].sum() / self.num_selected

        self.current_step += 1
        done = self.current_step >= 1  # For simplicity, one-step episodes
        next_state = self.state  # State remains the same in this basic setup
        info = {'selected_vehicles': self.vehicle_df.iloc[action_indices]['vehicle_id'].tolist()}

        return next_state, reward, done, info
