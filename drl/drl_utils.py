# drl/drl_utils.py

import numpy as np

def select_top_k_fuzzy_scores(vehicle_df, k):
    """
    Simple utility to select top-k vehicles based on fuzzy scores.
    """
    return vehicle_df.sort_values(by='fuzzy_score', ascending=False).head(k)

def reward_function(fuzzy_scores, fl_accuracy_improvement):
    """
    Compute reward for DRL agent combining fuzzy score and FL improvement
    """
    return np.mean(fuzzy_scores) * fl_accuracy_improvement
