# frontend/app.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import torch

from fl.models import VehicleMLP
from fl.client import FLClient
from fuzzy_logic.fuzzy_utils import compute_fuzzy_score
from database import db_utils

st.set_page_config(page_title="Vehicular FL + Fuzzy + DRL Dashboard", layout="wide")

# -------------------------
# Sidebar / Navigation
# -------------------------
st.sidebar.title("Navigation")
menu = st.sidebar.radio("Go to", ["Check Optimized Client", "Previous Checks"])

# -------------------------
# Option 1: Check Optimized Client
# -------------------------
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
        # Prepare vehicle dictionary
        vehicle = {
            'vehicle_id': vehicle_id,
            'speed': speed,
            'location_x': location_x,
            'location_y': location_y,
            'connectivity': connectivity,
            'computation_power': computation_power,
            'sensor_data': sensor_data
        }

        # -------------------------
        # Compute Fuzzy Score
        # -------------------------
        fuzzy_score = compute_fuzzy_score(
            connectivity_val=connectivity,
            computation_val=computation_power,
            mobility_val=speed,
            data_quality_val=sensor_data
        )

        # -------------------------
        # DRL Selection (simple top 3 fuzzy score simulation)
        # -------------------------
        # For demonstration, assume top 3 fuzzy scores are selected by DRL
        # In a real project, we can load trained DRL agent and predict selection
        # Here we simulate selection if fuzzy_score > 0.48
        drl_selected = fuzzy_score >= 0.48
        drl_selected = bool(drl_selected)

        # -------------------------
        # Save to MySQL
        # -------------------------
        db_utils.insert_vehicle_check(vehicle, fuzzy_score=fuzzy_score, drl_selected=drl_selected)

        # -------------------------
        # Display Results
        # -------------------------
        st.subheader("Vehicle Evaluation Result")
        st.write(f"**Fuzzy Score:** {fuzzy_score:.3f}")
        st.write(f"**Selected by DRL for FL:** {'Yes' if drl_selected else 'No'}")
        st.success("Vehicle evaluation saved to database!")

# -------------------------
# Option 2: Previous Checks
# -------------------------
elif menu == "Previous Checks":
    st.title("Previous Vehicle Checks")
    records = db_utils.get_vehicle_checks()
    if records:
        df = pd.DataFrame(records)
        st.dataframe(df)
    else:
        st.info("No vehicle checks found.")
