import numpy as np
import pandas as pd
from fuzzy_logic.fuzzy_utils import compute_scores_for_df

class FLEnvironment:
    """
    Environment for DRL agent to select vehicles for FL rounds.
    State: Vehicle fuzzy scores only
    Action: select a subset of vehicles
    Reward: average fuzzy score of selected vehicles
    """
    def __init__(self, vehicle_df, num_selected=3):
        # Compute fuzzy scores using improved fuzzy system
        self.vehicle_df = compute_scores_for_df(vehicle_df)
        self.num_vehicles = len(vehicle_df)
        self.num_selected = num_selected
        self.current_step = 0
        self.state = self.vehicle_df['fuzzy_score'].values

    def reset(self):
        self.current_step = 0
        self.state = self.vehicle_df['fuzzy_score'].values
        return self.state

    def step(self, action_indices):
        """
        action_indices: list of selected vehicle indices
        Returns: next_state, reward, done, info
        """
        selected = self.vehicle_df.iloc[action_indices]
        reward = np.mean(selected['fuzzy_score'].values)  # reward based on fuzzy score

        self.current_step += 1
        done = self.current_step >= 1  # one-step episode
        next_state = self.state
        info = {'selected_vehicles': selected['vehicle_id'].tolist()}

        return next_state, reward, done, info
