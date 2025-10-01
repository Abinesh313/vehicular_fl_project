#fuzzy_system.py
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Define fuzzy variables

# Inputs
connectivity = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'connectivity')
computation = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'computation')
mobility = ctrl.Antecedent(np.arange(0, 100, 1), 'mobility')  # speed km/h
data_quality = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'data_quality')

# Output
suitability = ctrl.Consequent(np.arange(0, 1.1, 0.1), 'suitability')

# Membership functions
connectivity['poor'] = fuzz.trimf(connectivity.universe, [0,0,0.5])
connectivity['average'] = fuzz.trimf(connectivity.universe, [0,0.5,1])
connectivity['good'] = fuzz.trimf(connectivity.universe, [0.5,1,1])

computation['low'] = fuzz.trimf(computation.universe, [0,0,0.5])
computation['medium'] = fuzz.trimf(computation.universe, [0,0.5,1])
computation['high'] = fuzz.trimf(computation.universe, [0.5,1,1])

mobility['slow'] = fuzz.trimf(mobility.universe, [0,0,50])
mobility['medium'] = fuzz.trimf(mobility.universe, [20,50,80])
mobility['fast'] = fuzz.trimf(mobility.universe, [50,100,100])

data_quality['low'] = fuzz.trimf(data_quality.universe, [0,0,0.5])
data_quality['medium'] = fuzz.trimf(data_quality.universe, [0,0.5,1])
data_quality['high'] = fuzz.trimf(data_quality.universe, [0.5,1,1])

suitability['low'] = fuzz.trimf(suitability.universe, [0,0,0.5])
suitability['medium'] = fuzz.trimf(suitability.universe, [0,0.5,1])
suitability['high'] = fuzz.trimf(suitability.universe, [0.5,1,1])

# Define rules
rule1 = ctrl.Rule(connectivity['good'] & computation['high'] & data_quality['high'] & mobility['medium'], suitability['high'])
rule2 = ctrl.Rule(connectivity['average'] | computation['medium'], suitability['medium'])
rule3 = ctrl.Rule(connectivity['poor'] | computation['low'] | mobility['fast'], suitability['low'])

# Control system
suit_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
suit_sim = ctrl.ControlSystemSimulation(suit_ctrl)

# Function to compute fuzzy score
def compute_fuzzy_score(connectivity_val, computation_val, mobility_val, data_quality_val):
    suit_sim.input['connectivity'] = connectivity_val
    suit_sim.input['computation'] = computation_val
    suit_sim.input['mobility'] = mobility_val
    suit_sim.input['data_quality'] = data_quality_val

    suit_sim.compute()
    return suit_sim.output['suitability']

# Example usage:
if __name__ == "__main__":
    score = compute_fuzzy_score(0.9, 0.8, 60, 0.7)
    print(f"Fuzzy Suitability Score: {score:.2f}")
