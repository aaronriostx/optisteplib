import numpy as np
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings('ignore')

# Define the parameters
E = 30*(10**6) # psi
nu = 0.30 # [-]
ri = 1 # in
ro = 2 # in
pi = 36000 # psi
sigma_y = 50000 # psi
PARAMS = np.array([E, nu, ri, ro, pi, sigma_y])

# Consistent time array
consistent_time_array = np.linspace(0, 1, num=11)

# Applied pressure load array
pressure_load_array = np.linspace(0, pi, num=11, endpoint=True)

# Import .npz derivative results
curtis_reid_data = np.load('curtis_reid_progress_data.npz')
auto_dx_data = np.load('autodx_progress_data.npz')
proj_method_data= np.load('projection_method_progress_data.npz')

# Abs. max radial displacement from nominal analysis
abs_max = 0.0033 # Hard-coded

# Get last derivatives and errors
combined_derivs = np.array([curtis_reid_data['deriv'][-1, -1],
                   auto_dx_data['deriv'][-1, -1],
                   proj_method_data['deriv'][-1, -1]])

combined_errors = np.array([curtis_reid_data['epsilon_t_all'][-1, -1],
                   auto_dx_data['TE_all'][-1, -1],
                   proj_method_data['TE_all'][-1, -1]])

combined_step_sizes = np.array([curtis_reid_data['h'][-1, -1],
                   auto_dx_data['h'][-1, -1],
                   proj_method_data['h'][-1, -1]])

# Normalize derivatives and errors
sensitivities = (sigma_y/abs_max)*combined_derivs
normalized_errors = (sigma_y/abs_max)*combined_errors

print(normalized_errors)

labels = [f"Curtis-Reid (h: {combined_step_sizes[0]:.3e})",
          f"AutoDX (h: {combined_step_sizes[1]:.3e})",
          f"Proj. Method (h: {combined_step_sizes[2]:.3e})"]

markers = ["o", "x", "s"]
colors = ["red", "orange", "purple"]

# Create figure and primary axis
fig, ax1 = plt.subplots(figsize=(10, 5))

# Specific indices for plot. i.e. [4:]
starting_idx = 4


# Plot line plots on primary y-axis
color1, color2, color3 = colors[0], colors[1], colors[2]
ax1.plot(pressure_load_array[starting_idx:], sensitivities[0][starting_idx:]*100, 'o-', color=color1, label=labels[0], linewidth=2, markersize=6, zorder=1)
ax1.plot(pressure_load_array[starting_idx:], sensitivities[1][starting_idx:]*100, 'o-', color=color2, label=labels[1], linewidth=2, markersize=6, zorder=1)
ax1.plot(pressure_load_array[starting_idx:], sensitivities[2][starting_idx:]*100, 'o-', color=color3, label=labels[2], linewidth=2, markersize=6, zorder=1)

ax1.set_xlabel('Applied Pressure [Pa]', fontsize=18)
ax1.set_ylabel(r'$S_{\sigma_{y}}^{u_{r}(r=r_{i})}$  [%]', fontsize=18, color='black')
ax1.tick_params(axis='y', labelcolor='black')
ax1.legend(loc='lower left')

# Create secondary y-axis
ax2 = ax1.twinx()

# Set up bar chart parameters
bar_width = 1000 # Width of each bar
offset = bar_width  # Spacing between bars

# Plot bars for each time point
for i, p in enumerate(pressure_load_array[starting_idx:]):
    ax2.bar(p - offset, normalized_errors[0][i+starting_idx]*100, bar_width, color=color1, alpha=0.6)
    ax2.bar(p, normalized_errors[1][i+starting_idx]*100, bar_width, color=color2, alpha=0.6)
    ax2.bar(p + offset, normalized_errors[2][i+starting_idx]*100, bar_width, color=color3, alpha=0.6)

ax2.set_ylabel(r'$\text{TE}_{\sigma_{y}}^{u_{r}(r=r_{i})}$ [%]', fontsize=18, color='black')
ax2.tick_params(axis='y', labelcolor='black')
ax2.set_yscale('log')  # Set secondary y-axis to logarithmic scale

# Adjust layout to prevent label cutoff
plt.tight_layout()

# Save the figure
plt.savefig('sensitivity_wrt_sigma_y_with_errors.png', dpi=300)