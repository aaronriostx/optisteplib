import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

from examples.analytical_twc.twc_equations import *

import warnings
warnings.filterwarnings('ignore')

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
gill_murray_derivs = np.load('twc_derivatives_gill_murray.npz')
auto_dx_derivs = np.load('twc_derivatives_auto_dx.npz')
proj_method_derivs = np.load('twc_derivatives_projection_method.npz')

nvars = curtis_reid_derivs['derivatives'].shape[0]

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
sensitivity_param_labels = [r"$S_{E}^{u_{r}(r)}$",
                        r"$S_{\nu}^{u_{r}(r)}$",
                        r"$S_{r_{i}}^{u_{r}(r)}$",
                        r"$S_{r_{o}}^{u_{r}(r)}$",
                        r"$S_{P_{i}}^{u_{r}(r)}$",
                        r"$S_{P_{o}}^{u_{r}(r)}$"]
# Temporary r data
# r_points_analytical = np.linspace(10, 20, num=20, endpoint=True)
r_points = np.linspace(10, 20, num=21, endpoint=True)

# Radial displacement analytical
radial_displacement_analytical = radial_displacement(PARAMS, num_nodes=21)
# radial_displacement_analytical_interp = np.interp(r_points, r_points_analytical, radial_displacement_analytical)
ur_abs_max = np.max(np.abs(radial_displacement_analytical))

# Compute analytical partial derivatives
J = np.zeros((6,21))

# Create a list of functions
f_array = [dudE_analytical, dudv_analytical,
           DuDri_analytical, DuDro_analytical,
           dudpi_analytical, dudpo_analytical]

for i in range(6):
       J[i] = f_array[i](PARAMS, num_nodes=21)

# Plot data
for i, ax in enumerate(axes):

    # Normalize factor
    normalize_factor = (PARAMS[i]/ur_abs_max)
    print(f'Param: {PARAMS[i]}')
    print(f'ur_abs_max: {ur_abs_max}')
    print(f'factor: {normalize_factor}')

    # Normalize sensitivities and express as percentage
    analytical_sensitivity = normalize_factor*100*J[i, :] # [%]
    CR_sensitivity = normalize_factor*100*curtis_reid_derivs['derivatives'][i, :] # [%]
    GM_sensitivity = normalize_factor*100*gill_murray_derivs['derivatives'][i, :] # [%]
    ADX_sensitivity = normalize_factor*100*auto_dx_derivs['derivatives'][i, :] # [%]
    PROJ_sensitivity = normalize_factor*100*proj_method_derivs['derivatives'][i, :] # [%]

    # First y-axis
    ax.plot(r_points, analytical_sensitivity, 'k', label='analytical')
    ax.scatter(r_points, CR_sensitivity, marker='o', facecolors='none', edgecolors='red', label='Curtis-Reid', zorder=2)
    ax.scatter(r_points, GM_sensitivity, marker='+', label='Gill-Murray', zorder=2)
    ax.scatter(r_points, ADX_sensitivity, marker='x', label='AutoDX', zorder=2)
    ax.scatter(r_points, PROJ_sensitivity, marker='s', facecolors='none', edgecolors='purple', label='Proj. Method', zorder=2)
    if i >= 3:
        ax.set_xlabel('Radial cooordinate, $r$ [m]', fontsize=18)
    ax.set_ylabel(f'{sensitivity_param_labels[i]} [\%]', fontsize=18)
    ax.tick_params(axis="y")

    # Y-ticks format
    num_of_ticks = 5
    tick_interval = (max(analytical_sensitivity) - min(analytical_sensitivity))/num_of_ticks
    ax.set_yticks(np.arange(min(analytical_sensitivity), max(analytical_sensitivity) + tick_interval*0.01, tick_interval))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

# Create one shared legend
fig.legend(
    labels=['Analytical', 'Curtis-Reid', 'Gill-Murray', 'AutoDX', 'Proj. Method'],
    loc='upper center',   # choose your location
    ncol=5,               # number of columns in legend
    fontsize=14,
    bbox_to_anchor=(0.5, 1.08)  # position relative to figure
)

# Plot settings
plt.tight_layout()
plt.savefig('twc_derivative_profiles.png', dpi=300, bbox_inches='tight')

# Second plot. Same figures but now plotting relative error profiles for each sensitivity
fig, axes = plt.subplots(2, 3, figsize=(10,5), dpi=300, sharey=True)
axes = axes.flatten()

# Plot data
for i, ax in enumerate(axes):

    # Normalize factor
    normalize_factor = (PARAMS[i]/ur_abs_max)
    print(f'Param: {PARAMS[i]}')
    print(f'ur_abs_max: {ur_abs_max}')
    print(f'factor: {normalize_factor}')

    # Normalize sensitivities and express as percentage
    analytical_sensitivity = normalize_factor*100*J[i, :] # [%]
    CR_sensitivity = normalize_factor*100*curtis_reid_derivs['derivatives'][i, :] # [%]
    GM_sensitivity = normalize_factor*100*gill_murray_derivs['derivatives'][i, :] # [%]
    ADX_sensitivity = normalize_factor*100*auto_dx_derivs['derivatives'][i, :] # [%]
    PROJ_sensitivity = normalize_factor*100*proj_method_derivs['derivatives'][i, :] # [%]

    rel_error_CR = (np.abs(analytical_sensitivity - CR_sensitivity)/np.abs(analytical_sensitivity ))*100
    rel_error_GM = (np.abs(analytical_sensitivity - GM_sensitivity)/np.abs(analytical_sensitivity ))*100
    rel_error_ADX = (np.abs(analytical_sensitivity- ADX_sensitivity)/np.abs(analytical_sensitivity ))*100
    rel_error_PROJ = (np.abs(analytical_sensitivity - PROJ_sensitivity)/np.abs(analytical_sensitivity ))*100
    
    # First y-axis
    ax.scatter(r_points, rel_error_CR, marker='o', facecolors='none', edgecolors='red', label='Curtis-Reid', zorder=2)
    ax.scatter(r_points, rel_error_GM, marker='+', label='Gill-Murray', zorder=2)
    ax.scatter(r_points, rel_error_ADX, marker='x', label='AutoDX', zorder=2)
    ax.scatter(r_points, rel_error_PROJ, marker='s', facecolors='none', edgecolors='purple', label='Proj. Method', zorder=2)
    
    if (i == 0) or (i == 3):
        ax.set_ylabel(f'Rel. Error [%]', fontsize=18)

    if i >= 3:
        ax.set_xlabel('Radial cooordinate, $r$ [m]', , fontsize=18)
    
    ax.tick_params(axis="y")
    ax.set_yscale("log")
    ax.set_ylim([10**(-6), 10**(2)])


    # Insert text label of the sensitivity
    ax.text(18, 10**(0.5), sensitivity_param_labels[i], fontsize=20, color='black')

# Create one shared legend
fig.legend(
    labels=['Curtis-Reid', 'Gill-Murray', 'AutoDX', 'Proj. Method'],
    loc='upper center',   # choose your location
    ncol=5,               # number of columns in legend
    fontsize=14,
    bbox_to_anchor=(0.5, 1.08)  # position relative to figure
)

# Plot settings
fig.tight_layout()
plt.savefig('twc_derivative_profiles_relative_error.png', dpi=300, bbox_inches='tight')

# 3rd plot. But taking the L2 norm and plotting using the rel_error arrays

# Initialize figure
fig, axes = plt.subplots(2, 3, figsize=(10,5), dpi=300)
axes = axes.flatten()
error_y_labels = [r"$|| \mathbf{E} ||_{\mathbf{u_{r}},E}$",
                    r"$|| \mathbf{E} ||_{\mathbf{u_{r}},\nu}$",
                    r"$|| \mathbf{E} ||_{\mathbf{u_{r}},r_{i}}$",
                    r"$|| \mathbf{E} ||_{\mathbf{u_{r}},r_{o}}$",
                    r"$|| \mathbf{E} ||_{\mathbf{u_{r}},P_{i}}$",
                    r"$|| \mathbf{E} ||_{\mathbf{u_{r}},P_{o}}$"]

# method_labels = ["central", "forward", "central", "central"]
method_labels = []

# Initialize error norm array
error_norms = np.zeros((6,4))

# Specify the option for np.linalg.norm
norm_option = 2

# Plot data
for i, ax in enumerate(axes):

    # Relative error arrays
    rel_error_CR = (np.abs(J[i, :] - curtis_reid_derivs['derivatives'][i, :])/np.abs(J[i, :] ))
    rel_error_GM = (np.abs(J[i, :] - gill_murray_derivs['derivatives'][i, :])/np.abs(J[i, :] ))
    rel_error_ADX = (np.abs(J[i, :] - auto_dx_derivs['derivatives'][i, :])/np.abs(J[i, :] ))
    rel_error_PROJ = (np.abs(J[i, :] - proj_method_derivs['derivatives'][i, :])/np.abs(J[i, :] ))

    # Compute error norms
    error_norm_CR = np.linalg.norm(rel_error_CR, ord=norm_option)/np.sqrt(len(rel_error_CR))*100
    error_norm_GM = np.linalg.norm(rel_error_GM, ord=norm_option)/np.sqrt(len(rel_error_CR))*100
    error_norm_ADX = np.linalg.norm(rel_error_ADX, ord=norm_option)/np.sqrt(len(rel_error_CR))*100
    error_norm_PROJ = np.linalg.norm(rel_error_PROJ, ord=norm_option)/np.sqrt(len(rel_error_CR))*100

    # Append to error_norms
    error_norms[i,:] = np.array([error_norm_CR, error_norm_GM, error_norm_ADX, error_norm_PROJ])

    # Plot it
    x = ['Curtis-Reid', 'Gill-Murray', 'AutoDX', 'Proj. Method']
    bars_data = [error_norm_CR, error_norm_GM, error_norm_ADX, error_norm_PROJ]
    colors = ['red', 'blue', 'orange', 'purple']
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
    ax.set_xticklabels(x, rotation=45, fontsize=8)
    ax.set_ylabel(f'{error_y_labels[i]} [%]', fontsize=16)
    ax.tick_params(axis="y")
    ax.set_yscale('log')
    ax.set_ylim([10**(-5), 10**(0)])
    # Show intermediate ticks
    ax.yaxis.set_major_locator(plt.LogLocator(base=10, numticks=15))
    ax.yaxis.set_minor_locator(plt.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=15))



# Lets compute the nondimensional errors as well
# factors = np.abs(PARAMS)/ur_abs_max
# nondimensional_error_CR = (np.abs(curtis_reid_derivs['derivatives'] - J_interp)/np.abs(J_interp)*100)
# nondimensional_error_GM = (np.abs(gill_murray_derivs['derivatives'] - J_interp)/np.abs(J_interp)*100)
# nondimensional_error_ADX = (np.abs(auto_dx_derivs['derivatives'] - J_interp)/np.abs(J_interp)*100)
# nondimensional_error_PROJ = (np.abs(proj_method_derivs['derivatives'] - J_interp)/np.abs(J_interp)*100)

# # Now print out max and average for each method
# print('Non-dimensionalized max errors:')
# print(f'Curtis-Reid: {np.max(nondimensional_error_CR)} %, Gill-Murray: {np.max(nondimensional_error_GM)} %, AutoDX: {np.max(nondimensional_error_ADX)} %, Proj. Method: {np.max(nondimensional_error_PROJ)} %,')
# print('')

# # Now print out max and average for each method
# print('Non-dimensionalized mean errors:')
# print(f'Curtis-Reid: {np.mean(nondimensional_error_CR)} %, Gill-Murray: {np.mean(nondimensional_error_GM)} %, AutoDX: {np.mean(nondimensional_error_ADX)} %, Proj. Method: {np.mean(nondimensional_error_PROJ)} %,')

# Plot settings
plt.tight_layout()
plt.savefig('twc_derivative_error_norms.png', dpi=300)
