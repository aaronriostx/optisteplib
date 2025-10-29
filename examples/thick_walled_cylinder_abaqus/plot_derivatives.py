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
auto_dx_derivs = np.load('twc_derivatives_auto_dx.npz')
proj_method_derivs = np.load('twc_derivatives_projection_method.npz')

nvars = curtis_reid_derivs['derivatives'].shape[0]

# Initialize figure
fig, axes = plt.subplots(2, 3, figsize=(12,6), dpi=300)
axes = axes.flatten()

# Select parameter ID
param_ids = np.array([0, 1, 2, 3, 4, 5])
deriv_param_labels = [r"$\frac{\partial u_{r}}{\partial E}$",
                        r"$\frac{\partial u_{r}}{\partial \nu}$",
                        r"$\frac{D u_{r}}{D r_{i}}$",
                        r"$\frac{D u_{r}}{D r_{o}}$",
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
for i, ax in enumerate(axes):

    # First y-axis
    ax.plot(r_points_analytical, J[i, :], 'k', label='analytical')
    ax.scatter(r_points, curtis_reid_derivs['derivatives'][i, :], marker='o', facecolors='none', edgecolors='red', label='Curtis-Reid', zorder=2)
    # ax.scatter(r_points, gill_murray_derivs['derivatives'][i, :], marker='+', label='Gill-Murray', zorder=2)
    ax.scatter(r_points, auto_dx_derivs['derivatives'][i, :], marker='x', label='AutoDX', zorder=2)
    ax.scatter(r_points, proj_method_derivs['derivatives'][i, :], marker='d', label='Proj. Method', zorder=2)
    ax.set_xlabel('Radial cooordinate, $r$')
    ax.set_ylabel(f'{deriv_param_labels[i]}', fontsize=16)
    ax.tick_params(axis="y")
    ax.legend()

# Plot settings
plt.tight_layout()
plt.savefig('twc_derivative_profiles.png', dpi=300)

# # Initialize figure
# fig, axes = plt.subplots(2, 3, figsize=(12,6), dpi=300)
# axes = axes.flatten()
# error_y_labels = [r"$|| \mathbf{E} ||_{\mathbf{u_{r}},E}$",
#                     r"$|| \mathbf{E} ||_{\mathbf{u_{r}},\nu}$",
#                     r"$|| \mathbf{E} ||_{\mathbf{u_{r}},r_{i}}$",
#                     r"$|| \mathbf{E} ||_{\mathbf{u_{r}},r_{o}}$",
#                     r"$|| \mathbf{E} ||_{\mathbf{u_{r}},P_{i}}$",
#                     r"$|| \mathbf{E} ||_{\mathbf{u_{r}},P_{o}}$"]

# method_labels = ["central"]

# # Plot data
# for i, ax in enumerate(axes):

#     # Compute L2 norm against analytical data for each method
#     relative_error_CR = np.abs(curtis_reid_derivs['derivatives'][i, :] - J[i, :])/np.abs(J[i, :])
#     error_norm_CR = np.linalg.norm(relative_error_CR, ord=2)

#     # relative_error_GM = np.abs(deriv_GM[i, :] - J[i, :])/np.abs(J[i, :])
#     # error_norm_GM = np.linalg.norm(relative_error_GM, ord=2)

#     # relative_error_ADX = np.abs(deriv_ADX[i, :] - J[i, :])/np.abs(J[i, :])
#     # error_norm_ADX = np.linalg.norm(relative_error_ADX, ord=2)

#     # Plot it
#     x = ['Curtis-Reid']
#     bars_data = [error_norm_CR]
#     colors = ['green']
#     bars = ax.bar(x, bars_data, color=colors)

#     for bar, label in zip(bars, method_labels): 
#         height = bar.get_height()
#         ax.text(
#             bar.get_x() + bar.get_width() / 2,  # x: middle of the bar
#             height/4,                        # y: halfway up the bar
#             label,                             # text label
#             ha='center', va='center',          # center alignment
#             fontsize=8, color='black',        # text styling
#             fontweight='bold'
#                 )

#     ax.set_ylabel(f'{error_y_labels[i]}', fontsize=16)
#     ax.set_yscale('log')
#     ax.set_ylim([10**(-16), 10**(0)])

# # Plot settings
# plt.tight_layout()
# plt.savefig('twc_derivative_errors.png', dpi=300)