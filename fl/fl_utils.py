# fl/fl_utils.py

import torch
import torch.nn.functional as F

def fedavg(models):
    """
    Federated Averaging: Average the weights of multiple client models.
    Args:
        models (list): List of state_dicts from client models
    Returns:
        dict: Averaged model state_dict
    """
    avg_model = {}
    for key in models[0].keys():
        avg_model[key] = sum([m[key] for m in models]) / len(models)
    return avg_model

def evaluate_model(model, X, y):
    """
    Evaluate a PyTorch model on given data.
    Args:
        model (torch.nn.Module): Trained model
        X (torch.Tensor): Feature tensor
        y (torch.Tensor): Target tensor
    Returns:
        float: Accuracy score (0-1)
    """
    model.eval()
    with torch.no_grad():
        outputs = model(X)
        _, predicted = torch.max(outputs.data, 1)
        total = y.size(0)
        correct = (predicted == y).sum().item()
    return correct / total if total > 0 else 0

def df_to_tensor(df, feature_cols, target_col):
    """
    Convert a Pandas DataFrame to PyTorch tensors.
    Args:
        df (pd.DataFrame): DataFrame containing features and target
        feature_cols (list): List of feature column names
        target_col (str): Target column name
    Returns:
        X, y (torch.Tensor, torch.Tensor)
    """
    X = torch.tensor(df[feature_cols].values, dtype=torch.float32)
    y = torch.tensor(df[target_col].values, dtype=torch.long)
    return X, y
