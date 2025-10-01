import pandas as pd
from drl.environment import FLEnvironment
from drl.drl_agent import DQNAgent

# Load vehicle dataset
df = pd.read_csv("data/vehicle_data.csv")

# Initialize environment and agent
env = FLEnvironment(df, num_selected=3)
agent = DQNAgent(state_dim=len(df), action_dim=len(df))

state = env.reset()
done = False

while not done:
    action_indices = agent.act(state)[:env.num_selected]
    next_state, reward, done, info = env.step(action_indices)
    print(f"Selected Vehicles: {info['selected_vehicles']}, Reward: {reward:.3f}")
