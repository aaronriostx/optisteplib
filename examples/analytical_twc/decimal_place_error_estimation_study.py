import numpy as np
import optistep as opti
import matplotlib.pyplot as plt

import math

# Function to truncate decimals
def truncate_decimals(x: float, n: int) -> float:
    factor = 10.0 ** n
    return math.trunc(x * factor) / factor

# Specific function to automatically truncate radial displacement at the inner radius
def radial_displacement_truncated(PARAMS, num_accurate_decimals=None):
    ur_ri = radial_displacement(PARAMS, num_nodes=1)[0]
    if num_accurate_decimals:
        ur_ri = truncate_decimals(ur_ri, num_accurate_decimals)
    return np.array([ur_ri])


# Import the twc equations
from examples.analytical_twc.twc_equations import *

# Define the scalar parameters
E = 2100000
nu = 0.28
ri = 10
ro = 20
pi = 10
po = 1000

# Store input parameters in array
PARAMS = np.array([E, nu, ri, ro, pi, po])

# Array of decimal place study (16, 15, 14, 13 ,...)
num_accurate_decimals_array = np.flip(np.arange(1,17))

# Initialize arrays
TE_normalized_array = []
RE_normalized_array = []
TOTAL_error_normalized_array = []
relative_h_opt_array = []
sensitivity_array = []

for num_a_d in num_accurate_decimals_array:
    # Compute radial displacement
    ur_ri = radial_displacement_truncated(PARAMS, num_accurate_decimals=num_a_d)[0]

    f_kwargs = {
    'num_accurate_decimals': num_a_d}
    p_flags = np.zeros(len(PARAMS))
    p_flags[0] = 1
    p_filename = 'proj_accuracy_data'
    h_opt, deriv = opti.projection_method(radial_displacement_truncated, PARAMS, perturbation_flags=p_flags, 
                                          verbose=False, scale_factor=1e7, progress_data=True, progress_filename=p_filename,
                                          **f_kwargs)
    # Load progress data
    prog_data = np.load(f'{p_filename}.npz')

    # Extract the TE and RE and normalize
    TE = prog_data['TE_all'][-1][0][0]
    RE = prog_data['RE_all'][-1][0][0]
    TE_normalized = (E/np.abs(ur_ri))*TE*100
    RE_normalized = (E/np.abs(ur_ri))*RE*100
    TOTAL_error_normalized = (TE_normalized + RE_normalized)*100 # [%]

    # Normalize the sensitivity as well
    sensitivity = (E/np.abs(ur_ri))*deriv[0]*100 # [%]

    # Report relative step size
    relative_h_opt = (1/E)*h_opt*100 # [%]

    print(f'num_accurate_decimals: {num_a_d}, h_opt: {h_opt[0]}, sensitivity: {sensitivity}')
    print(f'TE_normalized: {TE_normalized}, RE_normalized: {RE_normalized}')
    print(f'Total error normalized: {TOTAL_error_normalized}')

    # Append
    TE_normalized_array.append(TE_normalized)
    RE_normalized_array.append(RE_normalized)
    TOTAL_error_normalized_array.append(TOTAL_error_normalized)
    relative_h_opt_array.append(relative_h_opt)
    sensitivity_array.append(sensitivity)

# Make a plot

plt.figure(figsize=(5,5), dpi=300)
plt.plot(num_accurate_decimals_array, TOTAL_error_normalized_array, 'o-')
plt.gca().invert_xaxis()
plt.xlabel('Num. of accurate decimals')
plt.ylabel('Normalized Truncation Error, $TE_{E}^{u_{r}}$ [%]')
plt.xticks(range(1,17))
plt.yscale('log')
plt.show()
