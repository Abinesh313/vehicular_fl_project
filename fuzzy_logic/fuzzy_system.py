import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ---------------------------
# Define fuzzy variables
# ---------------------------

# Inputs
connectivity = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'connectivity')
computation = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'computation')
mobility = ctrl.Antecedent(np.arange(0, 120, 1), 'mobility')  # vehicle speed (km/h)
data_quality = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'data_quality')

# Output
suitability = ctrl.Consequent(np.arange(0, 1.1, 0.1), 'suitability')

# ---------------------------
# Membership functions
# ---------------------------

# Connectivity
connectivity['poor'] = fuzz.trimf(connectivity.universe, [0, 0, 0.3])
connectivity['average'] = fuzz.trimf(connectivity.universe, [0.2, 0.5, 0.8])
connectivity['good'] = fuzz.trimf(connectivity.universe, [0.7, 1, 1])

# Computation power
computation['low'] = fuzz.trimf(computation.universe, [0, 0, 0.4])
computation['medium'] = fuzz.trimf(computation.universe, [0.3, 0.5, 0.7])
computation['high'] = fuzz.trimf(computation.universe, [0.6, 1, 1])

# Mobility (Speed)
mobility['slow'] = fuzz.trimf(mobility.universe, [0, 0, 40])
mobility['medium'] = fuzz.trimf(mobility.universe, [30, 55, 80])
mobility['fast'] = fuzz.trimf(mobility.universe, [70, 120, 120])

# Data quality
data_quality['low'] = fuzz.trimf(data_quality.universe, [0, 0, 0.4])
data_quality['medium'] = fuzz.trimf(data_quality.universe, [0.3, 0.5, 0.7])
data_quality['high'] = fuzz.trimf(data_quality.universe, [0.6, 1, 1])

# Suitability (Output)
suitability['low'] = fuzz.trimf(suitability.universe, [0, 0, 0.4])
suitability['medium'] = fuzz.trimf(suitability.universe, [0.3, 0.5, 0.7])
suitability['high'] = fuzz.trimf(suitability.universe, [0.6, 1, 1])

# ---------------------------
# Define fuzzy rules
# ---------------------------

# High suitability: good connectivity, strong computation, high data quality, medium speed
rule1 = ctrl.Rule(connectivity['good'] & computation['high'] &
                  data_quality['high'] & mobility['medium'], suitability['high'])

# Medium suitability: average connectivity/computation/data or slow speed
rule2 = ctrl.Rule(connectivity['average'] | computation['medium'] |
                  mobility['slow'] | data_quality['medium'], suitability['medium'])

# Low suitability: poor connectivity/computation/data or fast speed
rule3 = ctrl.Rule(connectivity['poor'] | computation['low'] |
                  data_quality['low'] | mobility['fast'], suitability['low'])

# ---------------------------
# Control system
# ---------------------------
suit_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
suit_sim = ctrl.ControlSystemSimulation(suit_ctrl)

# ---------------------------
# Function to compute fuzzy score (updated)
# ---------------------------
def compute_fuzzy_score(connectivity_val, computation_val, mobility_val, data_quality_val):
    # If any critical input is 0, suitability is automatically 0
    if connectivity_val == 0 or computation_val == 0 or data_quality_val == 0:
        return 0.0

    suit_sim.input['connectivity'] = connectivity_val
    suit_sim.input['computation'] = computation_val
    suit_sim.input['mobility'] = mobility_val
    suit_sim.input['data_quality'] = data_quality_val

    suit_sim.compute()
    return suit_sim.output['suitability']

# ---------------------------
# Example test
# ---------------------------
if __name__ == "__main__":
    speeds = [0, 20, 40, 60, 80, 100]
    test_cases = [
        (0.9, 0.8, s, 0.7) for s in speeds
    ] + [
        (0, 0.8, 60, 0.7),  # connectivity 0 case
        (0.9, 0, 60, 0.7),  # computation 0 case
        (0.9, 0.8, 60, 0)   # data_quality 0 case
    ]

    for c_val, comp_val, s_val, dq_val in test_cases:
        score = compute_fuzzy_score(c_val, comp_val, s_val, dq_val)
        print(f"Connectivity={c_val}, Computation={comp_val}, Speed={s_val}, Data Quality={dq_val} → Fuzzy Suitability Score: {score:.3f}")
