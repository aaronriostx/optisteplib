import numpy as np
import matplotlib.pyplot as plt
import steppy as sp

# Import .npz derivative results
curtis_reid_derivs = np.load('twc_derivatives_curtis_reid.npz')
gill_murray_derivs = np.load('twc_derivatives_gill_murray.npz')
auto_dx_derivs = np.load('twc_derivatives_auto_dx.npz')

# Initialize figure
nvars = curtis_reid_derivs['derivatives'].shape[0]

fig, ax = plt.subplots(nvars, 1, figsize=(8,17), dpi=300)

# Select parameter ID
param_ids = np.array([0, 1, 2, 3])
deriv_param_labels = [r"$\frac{\partial u_{r}}{\partial E}$",
                        r"$\frac{\partial u_{r}}{\partial \nu}$",
                        r"$\frac{\partial u_{r}}{\partial p_{i}}$",
                        r"$\frac{\partial u_{r}}{\partial p_{o}}$"]
# Temporary r data
r_points = np.linspace(10, 20, num=21, endpoint=True)

# Plot data
for param_id in param_ids:

    # First y-axis
    ax[param_id].plot(r_points, curtis_reid_derivs['derivatives'][param_id, :], 'k')
    ax[param_id].scatter(r_points, curtis_reid_derivs['derivatives'][param_id, :], marker='o', facecolors='none', edgecolors='red', label='Curtis-Reid', zorder=2)
    ax[param_id].scatter(r_points, gill_murray_derivs['derivatives'][param_id, :], marker='+', label='Gill-Murray', zorder=2)
    ax[param_id].scatter(r_points, auto_dx_derivs['derivatives'][param_id, :], marker='x', label='AutoDX', zorder=2)
    ax[param_id].set_xlabel('Radial cooordinate, $r$')
    ax[param_id].set_ylabel(f'{deriv_param_labels[param_id]}', fontsize=16)
    ax[param_id].tick_params(axis="y")
    ax[param_id].legend()

# Plot settings
plt.tight_layout()
plt.savefig('twc_derivative_profiles.png', dpi=300)