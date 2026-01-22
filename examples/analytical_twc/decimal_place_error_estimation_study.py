import numpy as np
import optistep as opti
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import BoundaryNorm, ListedColormap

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

# Specific function to automatically truncate dudE at the inner radius
def dudE_truncated(PARAMS, num_accurate_decimals=None):
    dudE_ri = dudE_analytical(PARAMS)[0]
    if num_accurate_decimals:
        dudE_ri = truncate_decimals(dudE_ri, num_accurate_decimals)
    return np.array([dudE_ri])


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

# Create figure with 2 subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), dpi=200)

# First subplot
ax1.plot(num_accurate_decimals_array, TE_normalized_array, 'o-')
ax1.set_xlabel('Num. of accurate decimals')
ax1.set_ylabel('Normalized Truncation Error, $TE_{E}^{u_{r}}$ [%]')
ax1.grid(True)
ax1.invert_xaxis()
ax1.set_yscale('log')
ax1.set_xticks(range(1,17))

# Second subplot
ax2.plot(num_accurate_decimals_array, sensitivity_array, 'o-')
ax2.set_xlabel('Num. of accurate decimals')
ax2.set_ylabel('Normalized sensitivity [%]')
ax2.grid(True)
ax2.invert_xaxis()
ax2.set_xticks(range(1,17))

# Adjust layout to prevent overlap
plt.tight_layout()
plt.show()

# Another study. A simple step size sweep and vary number of accurate decimal places
h_sweep = np.logspace(-12, 5, num=200)
num_accurate_decimals_array = np.arange(1,17)
# Initalize figure
fig, ax = plt.subplots(figsize=(8, 5), dpi=200)

# Choose a colormap
cmap = cm.get_cmap('coolwarm')  # You can use 'plasma', 'coolwarm', 'jet', etc.
bounds = np.arange(16 + 1)  # [0, 1, 2, ..., 16]
norm = BoundaryNorm(bounds, cmap.N)

for i, num_a_d in enumerate(num_accurate_decimals_array):

    # Compute analytical dudE given a fixed number of accurate decimals
    dudE_analytical_ri = dudE_truncated(PARAMS)

    # Initial FD array
    dudE_FD_array = []

    # Sweep through step sizes
    for h in h_sweep:
        h_input = np.ones(len(PARAMS))*h
        p_flags = np.zeros(len(PARAMS))
        p_flags[0] = 1
        f_kwargs = {
        'num_accurate_decimals': num_a_d}

        # Compute FD given a fixed number of accurate decimals and append
        dudE_FD = opti.jacobian(radial_displacement_truncated, PARAMS, h_input, perturbation_flags=p_flags, **f_kwargs)[0]
        dudE_FD_array.append(dudE_FD)
    
    # Compute relative error [%]
    relative_error = (np.abs(dudE_analytical_ri - dudE_FD_array)/np.abs(dudE_analytical_ri))*100

    # Set line color
    color = cmap(norm(i))

    # Plot data
    plt.plot(h_sweep, relative_error, color=color, label=f'Num. of accurate decimals: {num_a_d}')

# Plot settings
# Add colorbar
sm = cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])  # Required for the colorbar to work
cbar = plt.colorbar(sm, ax=ax, boundaries=bounds, ticks=np.arange(16))
cbar.set_label('Num. of accurate decimals', rotation=270, labelpad=20)

plt.xlabel('h')
plt.ylabel('Relative error [%]')
plt.xscale("log")
plt.yscale("log")
plt.xlim([10**(-5), 10**(5)])
plt.gca().invert_xaxis()
plt.tight_layout()
plt.show()


