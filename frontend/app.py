# frontend/app.py
import sys
import os
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import torch

from fl.models import VehicleMLP
from fl.client import FLClient
from fuzzy_logic.fuzzy_utils import compute_fuzzy_score
from database import db_utils
from drl.drl_agent import DQNAgent

st.set_page_config(page_title="Vehicular FL + Fuzzy + DRL Dashboard", layout="wide")

# ---------------------------
# Load trained DRL agent
# ---------------------------
state_dim = 5  # [speed, location_x, location_y, connectivity, computation_power]
action_dim = 2  # [Not Selected, Selected]

drl_agent = DQNAgent(state_dim=state_dim, action_dim=action_dim)

# Load saved model weights if available
if os.path.exists("drl_agent.pth"):
    drl_agent.model.load_state_dict(torch.load("drl_agent.pth"))
    drl_agent.model.eval()  # ensure deterministic
    st.sidebar.success("Trained DRL agent loaded!")

# ---------------------------
# Sidebar / Navigation
# ---------------------------
st.sidebar.title("Navigation")
menu = st.sidebar.radio("Go to", ["Check Optimized Client", "Previous Checks"])

# ---------------------------
# Option 1: Check Optimized Client
# ---------------------------
if menu == "Check Optimized Client":
    st.title("Check Optimized Vehicle Client")

    with st.form("vehicle_form"):
        vehicle_id = st.text_input("Vehicle ID", value="TN30AT0001")
        speed = st.number_input("Speed (km/h)", min_value=0.0, value=50.0)
        location_x = st.number_input("Location X", value=10.0)
        location_y = st.number_input("Location Y", value=20.0)
        connectivity = st.slider("Connectivity (0-1)", min_value=0.0, max_value=1.0, value=0.8)
        computation_power = st.slider("Computation Power (0-1)", min_value=0.0, max_value=1.0, value=0.7)
        sensor_data = st.slider("Sensor Data Quality (0-1)", min_value=0.0, max_value=1.0, value=1.0)
        submit = st.form_submit_button("Check Vehicle")

    if submit:
        vehicle = {
            'vehicle_id': vehicle_id,
            'speed': speed,
            'location_x': location_x,
            'location_y': location_y,
            'connectivity': connectivity,
            'computation_power': computation_power,
            'sensor_data': sensor_data
        }

        # ---------------------------
        # Compute fuzzy score
        # ---------------------------
        fuzzy_score = compute_fuzzy_score(
            connectivity_val=connectivity,
            computation_val=computation_power,
            mobility_val=speed,
            data_quality_val=sensor_data
        )

        # ---------------------------
        # DRL deterministic selection
        # ---------------------------
        state = [speed, location_x, location_y, connectivity, computation_power]
        drl_agent.model.eval()  # deterministic
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32)
            q_values = drl_agent.model(state_tensor)
            q_values_np = q_values.numpy() if isinstance(q_values, torch.Tensor) else q_values
            drl_selected = bool(torch.argmax(q_values).item() == 1)

        # ---------------------------
        # Combine fuzzy + DRL
        # Example: select if DRL says yes or fuzzy > 0.5
        # ---------------------------
        final_selection = drl_selected or (fuzzy_score > 0.5)

        # ---------------------------
        # Save to MySQL
        # Convert numpy.bool -> Python bool
        # ---------------------------
        db_utils.insert_vehicle_check(
            vehicle,
            fuzzy_score=float(fuzzy_score),
            drl_selected=bool(drl_selected)
        )

        # ---------------------------
        # Display Results
        # ---------------------------
        st.subheader("Vehicle Evaluation Result")
        st.write(f"**Fuzzy Score:** {fuzzy_score:.3f}")
        st.write(f"**DRL Q-Values:** Not Selected = {q_values_np[0]:.3f}, Selected = {q_values_np[1]:.3f}")
        st.write(f"**Selected by DRL for FL:** {'Yes' if drl_selected else 'No'}")
        st.write(f"**Final Selection (Fuzzy + DRL):** {'Yes' if final_selection else 'No'}")
        st.success("Vehicle evaluation saved to database!")

# ---------------------------
# Option 2: Previous Checks
# ---------------------------
elif menu == "Previous Checks":
    st.title("Previous Vehicle Checks")
    records = db_utils.get_vehicle_checks()
    if records:
        df = pd.DataFrame(records)
        st.dataframe(df)
    else:
        st.info("No vehicle checks found.")
