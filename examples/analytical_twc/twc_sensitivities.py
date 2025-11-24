import numpy as np
import optistep as opti
import matplotlib.pyplot as plt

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

# Define the 1d mesh
r_points = np.linspace(ri, ro, num=20)

# Compute radial displacement
radial_displacement_array = radial_displacement(PARAMS)

# Initialize analytical jacobian
J = np.zeros((6, 20))

# Create a list of functions
f_array = [dudE_analytical, dudv_analytical,
           DuDri_analytical, DuDro_analytical,
           dudpi_analytical, dudpo_analytical]

for i in range(6):
    J[i] = f_array[i](PARAMS)

# Let's also track the function calls from each method
radial_displacement = opti.call_counter(radial_displacement)
f_call_array = []

# Define max iters array
max_iters_array = [0, 1, 1000]
progress_filenames = ['CR.npz', 'GM.npz', 'ADX.npz', 'PM.npz']

# Compute optimal step sizes are derivatives with OptiStep
for idx, max_iters in enumerate(max_iters_array):
    h_opt_CR, deriv_CR = opti.curtis_reid(radial_displacement, PARAMS, 
                                          verbose=True, max_iters=max_iters, progress_data=True, progress_filename=progress_filenames[0])

    h_opt_GM, deriv_GM = opti.gill_murray(radial_displacement, PARAMS,
                                          verbose=True, max_iters=max_iters, progress_data=True, progress_filename=progress_filenames[1])

    h_opt_ADX, deriv_ADX = opti.auto_dx(radial_displacement, PARAMS, 
                                        verbose=True, max_iters=max_iters, progress_data=True, progress_filename=progress_filenames[2])

    h_opt_PROJ, deriv_PROJ = opti.projection_method(radial_displacement, PARAMS,
                                                    verbose=True, max_iters=max_iters, progress_data=True, progress_filename=progress_filenames[3])
    
    # Store the data
    # deriv_CR = np.load(progress_filenames[0])['deriv'][0]
    # deriv_GM = np.load(progress_filenames[1])['deriv'][0]
    # deriv_ADX = np.load(progress_filenames[2])['deriv'][0]
    # deriv_PROJ = np.load(progress_filenames[3])['deriv'][0]

    # Initialize bar figure
    fig, axes = plt.subplots(2, 3, figsize=(12,6), dpi=300)
    axes = axes.flatten()
    error_y_labels = [r"$|| \mathbf{E} ||_{\mathbf{u_{r}},E}$",
                    r"$|| \mathbf{E} ||_{\mathbf{u_{r}},\nu}$",
                    r"$|| \mathbf{E} ||_{\mathbf{u_{r}},r_{i}}$",
                    r"$|| \mathbf{E} ||_{\mathbf{u_{r}},r_{o}}$",
                    r"$|| \mathbf{E} ||_{\mathbf{u_{r}},P_{i}}$",
                    r"$|| \mathbf{E} ||_{\mathbf{u_{r}},P_{o}}$"]

    method_labels = ["central", "forward", "central", "central"]

    # Plot data
    for i, ax in enumerate(axes):

        # Compute L2 norm against analytical data for each method
        relative_error_CR = np.abs(deriv_CR[i, :] - J[i, :])/np.abs(J[i, :])
        error_norm_CR = np.linalg.norm(relative_error_CR, ord=2)

        relative_error_GM = np.abs(deriv_GM[i, :] - J[i, :])/np.abs(J[i, :])
        error_norm_GM = np.linalg.norm(relative_error_GM, ord=2)

        relative_error_ADX = np.abs(deriv_ADX[i, :] - J[i, :])/np.abs(J[i, :])
        error_norm_ADX = np.linalg.norm(relative_error_ADX, ord=2)

        relative_error_PROJ = np.abs(deriv_PROJ[i, :] - J[i, :])/np.abs(J[i, :])
        error_norm_PROJ = np.linalg.norm(relative_error_PROJ, ord=2)


        # Plot it
        x = ['Curtis-Reid', 'Gill-Murray', 'AutoDX', 'Proj. Method']
        bars_data = [error_norm_CR, error_norm_GM, error_norm_ADX, error_norm_PROJ]
        colors = ['green', 'orange', 'green']
        bars = ax.bar(x, bars_data, color=colors)

        for bar, label in zip(bars, method_labels):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,  # x: middle of the bar
                height/4,                        # y: halfway up the bar
                label,                             # text label
                ha='center', va='center',          # center alignment
                fontsize=8, color='black',        # text styling
                fontweight='bold'
                    )

        ax.set_ylabel(f'{error_y_labels[i]}', fontsize=16)
        ax.set_yscale('log')
        ax.set_ylim([10**(-16), 10**(0)])
        ax.set_xticklabels(x, rotation=45, fontsize=8)

    # Plot settings
    plt.tight_layout()
    plt.savefig(f'twc_derivative_error_bars_frame_{idx}.png', dpi=300)
    plt.close()

# Initialize figure
fig, axes = plt.subplots(2, 3, figsize=(10,5), dpi=300)
axes = axes.flatten()

# Select parameter ID
param_ids = np.array([0, 1, 2, 3, 4, 5])
deriv_param_labels = [r"$\frac{\partial u_{r}}{\partial E}$",
                      r"$\frac{\partial u_{r}}{\partial \nu}$",
                      r"$\frac{D u_{r}}{D r_{i}}$",
                      r"$\frac{D u_{r}}{D r_{o}}$",
                      r"$\frac{\partial u_{r}}{\partial P_{i}}$",
                      r"$\frac{\partial u_{r}}{\partial P_{o}}$"]

# Plot data
for i, ax in enumerate(axes):

    # First y-axis
    ax.plot(r_points, J[i, :], 'k', label='Analytical')
    ax.scatter(r_points, deriv_CR[i, :], marker='o', facecolors='none', edgecolors='red', label='Curtis-Reid', zorder=2)
    ax.scatter(r_points, deriv_GM[i, :], marker='+', label='Gill-Murray', zorder=2)
    ax.scatter(r_points, deriv_ADX[i, :], marker='x', label='AutoDX', zorder=2)
    ax.scatter(r_points, deriv_PROJ[i, :], marker='s', facecolor='none', edgecolor='purple', label='Proj. Method', zorder=2)
    if i >= 3:
        ax.set_xlabel('Radial cooordinate, $r$ [m]')
    ax.set_ylabel(f'{deriv_param_labels[i]}', fontsize=16)
    ax.tick_params(axis="y")

# Create one shared legend
fig.legend(
    labels=['Analytical', 'Curtis-Reid', 'Gill-Murray', 'AutoDX', 'Proj. Method'],
    loc='upper center',   # choose your location
    ncol=5,               # number of columns in legend
    fontsize=10,
    bbox_to_anchor=(0.5, 1.02)  # position relative to figure
)

# Plot settings
fig.tight_layout()
plt.savefig('twc_derivative_profiles.png', dpi=300)