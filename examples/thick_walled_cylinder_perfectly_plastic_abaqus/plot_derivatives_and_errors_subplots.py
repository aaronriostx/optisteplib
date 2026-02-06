import matplotlib.pyplot as plt
import numpy as np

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

labels = [f"Curtis-Reid",
          f"AutoDX",
          f"Proj. Method"]

markers = ["o", "x", "s"]
colors = ["red", "orange", "purple"]

# Specific indices for plot. i.e. [4:]
starting_idx = 5

# Marker size
m_size = 100

# Create figure with shared x-axis and NO SPACE between subplots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                                gridspec_kw={'hspace': 0})

# Top plot: Normalized sensitivity vs applied pressure load
color1, color2, color3 = colors[0], colors[1], colors[2]
ax1.plot(pressure_load_array[starting_idx:], sensitivities[0][starting_idx:]*100, 'k-', linewidth=2, zorder=3)
ax1.scatter(pressure_load_array[starting_idx:], sensitivities[0][starting_idx:]*100, marker=markers[0], label=labels[0], s=m_size, facecolors='none', edgecolors=color1, zorder=3)
ax1.scatter(pressure_load_array[starting_idx:], sensitivities[1][starting_idx:]*100, marker=markers[1], c=color2, label=labels[1], s=m_size, zorder=3)
ax1.scatter(pressure_load_array[starting_idx:], sensitivities[2][starting_idx:]*100, marker=markers[2], label=labels[2], s=m_size, facecolors='none', edgecolors=color3, zorder=3)

# Plot settings
ax1.set_ylabel(r'$S_{\sigma_{y}}^{u_{r}(r=r_{i})}$  [%]', fontsize=22, color='black')

# Add vertical gridlines at each datapoint for guidance
ax1.set_xticks(pressure_load_array[starting_idx:])
ax1.grid(axis='y', linestyle=':', linewidth=0.5, alpha=0.4, zorder=0)
ax1.grid(True, which='major', axis='x', linestyle='--', linewidth=1, alpha=0.6, zorder=0)

# Remove x-axis labels from top plot
ax1.tick_params(axis='x', which='both', bottom=False, labelbottom=False)

# Bottom plot: Errors on log scale
ax2.scatter(pressure_load_array[starting_idx:], normalized_errors[0][starting_idx:]*100, marker=markers[0], label=labels[0], s=m_size, facecolors='none', edgecolors=color1, zorder=3)
ax2.scatter(pressure_load_array[starting_idx:], normalized_errors[1][starting_idx:]*100, marker=markers[1], c=color2, label=labels[1], s=m_size, zorder=3)
ax2.scatter(pressure_load_array[starting_idx:], normalized_errors[2][starting_idx:]*100, marker=markers[2], label=labels[2], s=m_size, facecolors='none', edgecolors=color3, zorder=3)

# Plot settings
ax2.set_ylabel(r'$\text{TE}_{\sigma_{y}}^{u_{r}(r=r_{i})}$ [%]', fontsize=22, color='black')
ax2.set_xlabel('Applied Pressure [Pa]', fontsize=22)
ax2.set_yscale('log')
ax2.set_ylim([10**(-9), 10**(-5)])
ax2.grid(True, alpha=0.3, axis='both')
ax2.legend(fontsize=18)

# Add matching vertical gridlines
ax2.set_xticks(pressure_load_array[starting_idx:])
ax2.grid(True, which='major', axis='x', linestyle='--', linewidth=1, alpha=0.6, zorder=0)

# Optional: Add minor gridlines on log scale for better readability
ax2.grid(True, which='minor', axis='y', linestyle=':', linewidth=0.5, alpha=0.4, zorder=0)

# Add a horizontal dividing line between subplots
line = plt.Line2D([0, 1], [0, 0], transform=ax1.transAxes, 
                  color='black', linewidth=2)
ax1.add_line(line)

# Add green shaded region at last datapoint spanning both subplots
last_p_load = pressure_load_array[-1]
width = 1000  # Width of shaded region

# Shade in top subplot
ax1.axvspan(last_p_load - width/2, last_p_load + width/2, 
            color='green', alpha=0.2, zorder=1)

# Shade in bottom subplot
ax2.axvspan(last_p_load - width/2, last_p_load + width/2, 
            color='green', alpha=0.2, zorder=1)

# Add text annotation in figure coordinates to span both plots
# Position text box
fig.text(0.925, 0.15, 'Optimize $h_{opt}$\n at \n absolute \n max gradient', 
         ha='center', va='center', fontsize=12, 
         bbox=dict(boxstyle='round', facecolor='white', 
                   edgecolor='green', alpha=0.8, linewidth=2),
         rotation=0)

# Tick settings
label_size = 16
ax1.tick_params(axis='y', labelcolor='black', labelsize=label_size)
ax2.tick_params(axis='y', labelcolor='black', labelsize=label_size)
ax2.tick_params(axis='x', labelcolor='black', labelsize=label_size)

plt.tight_layout()

# Save the figure
plt.savefig('sensitivity_wrt_sigma_y_with_errors_2_subplots.png', dpi=300)