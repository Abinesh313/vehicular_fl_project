# drl_agent.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque

# ---------------------------
# DQN Network
# ---------------------------
class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# ---------------------------
# DQN Agent
# ---------------------------
class DQNAgent:
    def __init__(self, state_dim, action_dim, lr=0.001, gamma=0.9,
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.1):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        self.model = DQN(state_dim, action_dim)
        self.target_model = DQN(state_dim, action_dim)
        self.update_target()

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.memory = deque(maxlen=5000)

    # ---------------------------
    # Memory for replay
    # ---------------------------
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    # ---------------------------
    # Train using replay
    # ---------------------------
    def replay(self, batch_size=32):
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)
        for state, action, reward, next_state, done in minibatch:
            state_tensor = torch.tensor(state, dtype=torch.float32)
            next_state_tensor = torch.tensor(next_state, dtype=torch.float32)
            q_values = self.model(state_tensor)
            next_q_values = self.target_model(next_state_tensor)
            target = q_values.clone().detach()
            for a in range(len(action)):
                if done:
                    target[a] = reward
                else:
                    target[a] = reward + self.gamma * torch.max(next_q_values).item()
            loss = self.criterion(q_values, target)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    # ---------------------------
    # Update target network
    # ---------------------------
    def update_target(self):
        self.target_model.load_state_dict(self.model.state_dict())

    # ---------------------------
    # Deterministic selection
    # ---------------------------
    def predict_selection(self, state):
        """
        Predict if a vehicle is selected by DRL.
        Deterministic: returns consistent selection for same input.
        """
        self.model.eval()
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32)
            q_values = self.model(state_tensor)
            # action_dim = 2: [Not Selected, Selected]
            action = torch.argmax(q_values).item()
            return True if action == 1 else False

    # ---------------------------
    # Act for training (exploration)
    # ---------------------------
    def act(self, state):
        # During training, can keep exploration
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.action_dim, self.action_dim, replace=False)
        state_tensor = torch.tensor(state, dtype=torch.float32)
        q_values = self.model(state_tensor)
        return torch.topk(q_values, self.action_dim)[1].detach().numpy()
