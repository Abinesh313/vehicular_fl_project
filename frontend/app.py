# frontend/app.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import torch
from fl.models import VehicleMLP
from fuzzy_logic.fuzzy_utils import compute_fuzzy_score
from database import db_utils

st.set_page_config(page_title="Vehicular FL + Fuzzy Dashboard", layout="wide")

# ---------------------------
# Load trained global model
# ---------------------------
state_dim = 5  # [speed, location_x, location_y, connectivity, computation_power]
global_model = VehicleMLP()
if os.path.exists("global_model.pth"):
    global_model.load_state_dict(torch.load("global_model.pth"))
    global_model.eval()
    st.sidebar.success("Pretrained global FL model loaded!")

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

        # Compute fuzzy score
        fuzzy_score = compute_fuzzy_score(
            connectivity_val=connectivity,
            computation_val=computation_power,
            mobility_val=speed,
            data_quality_val=sensor_data
        )

        # Prepare feature tensor for prediction
        state_tensor = torch.tensor([[speed, location_x, location_y, connectivity, computation_power]],
                                    dtype=torch.float32)
        with torch.no_grad():
            outputs = global_model(state_tensor)
            predicted_class = torch.argmax(outputs, dim=1).item()
            fl_selected = bool(predicted_class)  # 1 = selected, 0 = not selected

        # Save to MySQL
        db_utils.insert_vehicle_check(vehicle, fuzzy_score=fuzzy_score, drl_selected=fl_selected)

        # Display Results
        st.subheader("Vehicle Evaluation Result")
        st.write(f"**Fuzzy Score:** {fuzzy_score:.3f}")
        st.write(f"**Selected by FL model:** {'Yes' if fl_selected else 'No'}")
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
