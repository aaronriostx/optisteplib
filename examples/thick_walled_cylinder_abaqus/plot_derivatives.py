import numpy as np
import matplotlib.pyplot as plt

from examples.analytical_twc.twc_equations import *

# Define the parameters
E = 2100000
nu = 0.28
ri = 10
ro = 20
pi = 10
po = 1000
PARAMS = np.array([E, nu, ri, ro, pi, po])

# Import .npz derivative results
curtis_reid_derivs = np.load('twc_derivatives_curtis_reid.npz')
# gill_murray_derivs = np.load('twc_derivatives_gill_murray.npz')
# auto_dx_derivs = np.load('twc_derivatives_auto_dx.npz')

# Initialize figure
nvars = curtis_reid_derivs['derivatives'].shape[0]

fig, ax = plt.subplots(nvars, 1, figsize=(8,17), dpi=300)

# Select parameter ID
param_ids = np.array([0, 1, 2, 3, 4, 5])
deriv_param_labels = [r"$\frac{\partial u_{r}}{\partial E}$",
                        r"$\frac{\partial u_{r}}{\partial \nu}$",
                        r"$\frac{\partial u_{r}}{\partial r_{i}}$",
                        r"$\frac{\partial u_{r}}{\partial r_{o}}$",
                        r"$\frac{\partial u_{r}}{\partial P_{i}}$",
                        r"$\frac{\partial u_{r}}{\partial P_{o}}$"]
# Temporary r data
r_points_analytical = np.linspace(10, 20, num=20, endpoint=True)
r_points = np.linspace(10, 20, num=21, endpoint=True)

# Compute analytical partial derivatives
J = np.zeros((6,20))

# Create a list of functions
f_array = [dudE_analytical, dudv_analytical,
           DuDri_analytical, DuDro_analytical,
           dudpi_analytical, dudpo_analytical]

for i in range(6):
       J[i] = f_array[i](PARAMS)

# Plot data
for param_id in param_ids:

    # First y-axis
    ax[param_id].plot(r_points_analytical, J[param_id, :], 'k', label='analytical')
    ax[param_id].scatter(r_points, curtis_reid_derivs['derivatives'][param_id, :], marker='o', facecolors='none', edgecolors='red', label='Curtis-Reid', zorder=2)
    # ax[param_id].scatter(r_points, gill_murray_derivs['derivatives'][param_id, :], marker='+', label='Gill-Murray', zorder=2)
    # ax[param_id].scatter(r_points, auto_dx_derivs['derivatives'][param_id, :], marker='x', label='AutoDX', zorder=2)
    ax[param_id].set_xlabel('Radial cooordinate, $r$')
    ax[param_id].set_ylabel(f'{deriv_param_labels[param_id]}', fontsize=16)
    ax[param_id].tick_params(axis="y")
    ax[param_id].legend()

# Plot settings
plt.tight_layout()
plt.savefig('twc_derivative_profiles.png', dpi=300)
