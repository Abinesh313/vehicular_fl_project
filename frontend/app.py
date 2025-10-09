# frontend/app.py
import sys
import os
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import torch
import plotly.express as px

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
    drl_agent.model.eval()
    st.sidebar.success("Trained DRL agent loaded!")

# ---------------------------
# Sidebar / Navigation
# ---------------------------
st.sidebar.title("Navigation")
section = st.sidebar.selectbox("Choose Section", ["Check Vehicle", "Previous Checks", "Graphs"])

# ---------------------------
# Section 1: Check Vehicle
# ---------------------------
if section == "Check Vehicle":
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

        # DRL deterministic selection
        state = [speed, location_x, location_y, connectivity, computation_power]
        drl_agent.model.eval()
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32)
            q_values = drl_agent.model(state_tensor)
            q_values_np = q_values.numpy() if isinstance(q_values, torch.Tensor) else q_values
            drl_selected = bool(torch.argmax(q_values).item() == 1)

        # Weighted combined score selection
        q_selected = q_values_np[1]
        q_not_selected = q_values_np[0]
        q_total = q_selected + q_not_selected
        q_norm = q_selected / q_total if q_total != 0 else 0

        # Combine fuzzy and DRL scores
        weight_fuzzy = 0.6
        weight_drl = 0.4
        combined_score = weight_fuzzy * fuzzy_score + weight_drl * q_norm

        # Determine final selection
        final_selection = combined_score >= 0.5  # threshold can be tuned
        st.write(f"**Combined Score (Fuzzy + DRL):** {combined_score:.3f}")

        # Save to MySQL
        db_utils.insert_vehicle_check(
            vehicle,
            fuzzy_score=float(fuzzy_score),
            drl_q_values=q_values_np.tolist(),
            drl_selected=bool(drl_selected),
            final_selection=bool(final_selection)
        )

        # Display Results
        st.subheader("Vehicle Evaluation Result")
        st.write(f"**Fuzzy Score:** {fuzzy_score:.3f}")
        st.write(f"**DRL Q-Values:** Not Selected = {q_values_np[0]:.3f}, Selected = {q_values_np[1]:.3f}")
        st.write(f"**Selected by DRL for FL:** {'Yes' if drl_selected else 'No'}")
        st.write(f"**Final Selection (Weighted Fuzzy + DRL):** {'Yes' if final_selection else 'No'}")
        st.success("Vehicle evaluation saved to database!")

# ---------------------------
# Section 2: Previous Checks
# ---------------------------
elif section == "Previous Checks":
    st.title("Previous Vehicle Checks")
    records = db_utils.get_vehicle_checks()
    if records:
        df = pd.DataFrame(records)

        # Ensure drl_q_values exists
        if 'drl_q_values' in df.columns:
            df['q_selected'] = df['drl_q_values'].apply(lambda x: x[1] if isinstance(x, (list, np.ndarray)) else 0)
        else:
            df['q_selected'] = 0

        # Compute combined score
        df['combined_score'] = 0.6 * df['fuzzy_score'] + 0.4 * df['q_selected']

        # Show top 5 vehicles
        top5 = df.sort_values(by='combined_score', ascending=False).head(5)
        st.subheader("Top 5 Vehicles (Combined Score)")
        st.dataframe(top5[['vehicle_id', 'fuzzy_score', 'q_selected', 'combined_score', 'final_selection']])

        # Show all records below
        st.subheader("All Vehicle Checks")
        st.dataframe(df[['vehicle_id', 'fuzzy_score', 'q_selected', 'combined_score', 'final_selection']])
    else:
        st.info("No vehicle checks found.")

# ---------------------------
# Section 3: Graphs
# ---------------------------
elif section == "Graphs":
    st.title("Vehicle Checks Graphs")
    records = db_utils.get_vehicle_checks()
    
    if not records:
        st.info("No vehicle checks found.")
    else:
        df = pd.DataFrame(records)

        # Ensure drl_q_values exists
        if 'drl_q_values' in df.columns:
            df['q_selected'] = df['drl_q_values'].apply(lambda x: x[1] if isinstance(x, (list, np.ndarray)) else 0)
            df['q_not_selected'] = df['drl_q_values'].apply(lambda x: x[0] if isinstance(x, (list, np.ndarray)) else 0)
        else:
            df['q_selected'] = 0
            df['q_not_selected'] = 0

        # Compute combined score
        df['combined_score'] = 0.6 * df['fuzzy_score'] + 0.4 * df['q_selected']

        # User selects which graph to display
        graph_options = [
            "Fuzzy Score Distribution",
            "DRL Q-Values Scatter",
            "Fuzzy vs Combined Score",
            "Final Selection Count"
        ]
        selected_graph = st.selectbox("Select Graph to Display", graph_options)

        if selected_graph == "Fuzzy Score Distribution":
            fig1 = px.histogram(df, x='fuzzy_score', nbins=10, title="Fuzzy Score Distribution")
            st.plotly_chart(fig1, use_container_width=True)

        elif selected_graph == "DRL Q-Values Scatter":
            fig2 = px.scatter(df, x='q_not_selected', y='q_selected', color='final_selection',
                              title="DRL Q-Values Scatter", 
                              labels={'q_not_selected': 'Q-Not Selected', 'q_selected': 'Q-Selected'})
            st.plotly_chart(fig2, use_container_width=True)

        elif selected_graph == "Fuzzy vs Combined Score":
            fig3 = px.scatter(df, x='fuzzy_score', y='combined_score', color='final_selection',
                              title="Fuzzy vs Combined Score")
            st.plotly_chart(fig3, use_container_width=True)

        elif selected_graph == "Final Selection Count":
            fig4 = px.pie(df, names='final_selection', title="Final Selection Count")
            st.plotly_chart(fig4, use_container_width=True)
