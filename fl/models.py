#fl/models.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class VehicleMLP(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=16, output_dim=2):
        super(VehicleMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def evaluate_model(model, X, y):
    """
    Evaluate accuracy of a trained model on given dataset.
    """
    model.eval()
    with torch.no_grad():
        outputs = model(X)
        _, predicted = torch.max(outputs.data, 1)
        total = y.size(0)
        correct = (predicted == y).sum().item()
    return correct / total if total > 0 else 0

