# fuzzy_logic/fuzzy_utils.py

from .fuzzy_system import compute_fuzzy_score  # <-- fixed import
import pandas as pd

def compute_scores_for_df(df):
    """
    Compute fuzzy suitability scores for all vehicles in a DataFrame.
    Adds a new column 'fuzzy_score'.
    Args:
        df (pd.DataFrame): DataFrame with vehicle features
    Returns:
        pd.DataFrame: Updated DataFrame with fuzzy scores
    """
    scores = []
    for idx, row in df.iterrows():
        score = compute_fuzzy_score(
            connectivity_val=row['connectivity'],
            computation_val=row['computation_power'],
            mobility_val=row['speed'],
            data_quality_val=row['sensor_data']
        )
        scores.append(score)
    df['fuzzy_score'] = scores
    return df

def compute_score_for_vehicle(vehicle_row):
    """
    Compute fuzzy score for a single vehicle row.
    Args:
        vehicle_row (pd.Series): Single vehicle features
    Returns:
        float: Fuzzy suitability score (0-1)
    """
    return compute_fuzzy_score(
        connectivity_val=vehicle_row['connectivity'],
        computation_val=vehicle_row['computation_power'],
        mobility_val=vehicle_row['speed'],
        data_quality_val=vehicle_row['sensor_data']
    )

# Example usage
if __name__ == "__main__":
    df = pd.read_csv("data/vehicle_data.csv")
    df = compute_scores_for_df(df)
    print(df[['vehicle_id','fuzzy_score']])
