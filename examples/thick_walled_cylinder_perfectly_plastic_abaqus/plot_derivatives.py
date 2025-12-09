import numpy as np
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings('ignore')

# from compute_twc_derivatives import E, nu, ri, ro, pi, sigma_y, consistent_time_array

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

# Import .npz derivative results
curtis_reid_derivs = np.load('twc_derivatives_curtis_reid.npz')
gill_murray_derivs = np.load('twc_derivatives_gill_murray.npz')
auto_dx_derivs = np.load('twc_derivatives_auto_dx.npz')
proj_method_derivs = np.load('twc_derivatives_projection_method.npz')

combined_derivs = [curtis_reid_derivs, gill_murray_derivs, auto_dx_derivs, proj_method_derivs]
labels = ["Curtis-Reid", "Gill-Murray", "AutoDX", "Proj. Method"]
markers = ["o", "+", "x", "s"]
colors = ["red", "blue", "orange", "purple"]
nvars = curtis_reid_derivs['derivatives'].shape[0]

# Abs. max radial displacement from nominal analysis
abs_max = 0.0033 # Hard-coded

# Figure: normalized sensitivity w.r.t sigma_y vs. time
plt.figure(figsize=(4, 4))
for idx, method in enumerate(combined_derivs):
    deriv = method['derivatives'][-1, :]
    sensitivity = (sigma_y/abs_max)*deriv
    print(sensitivity)
    plt.scatter(consistent_time_array, sensitivity, label=labels[idx], marker=markers[idx], edgecolors=colors[idx], alpha=0.5)

plt.xlabel('Time [s]')
plt.ylabel(r'$S_{\sigma_{y}}^{u_{r}(r=r_{i})}$')
plt.legend()
plt.tight_layout()
plt.savefig('sensitivity_wrt_sigma_y.png', dpi=300)

# Surface plot of iterations, time points and error
data = np.load('autodx_progress_data.npz')
truncation_error_values = data['TE_all'][:, -1, :][1:]
total_iters = truncation_error_values.shape[0]
iter_array = np.arange(1, total_iters+1)

# Create meshgrid for surface plot
T, I = np.meshgrid(consistent_time_array, iter_array)

# Surface plot of iterations, time points and error
data = np.load('projection_method_progress_data.npz')
truncation_error_values2 = data['TE_all'][:, -1, :]
total_iters = truncation_error_values2.shape[0]
iter_array = np.arange(1, total_iters+1)

# Create meshgrid for surface plot
T2, I2 = np.meshgrid(consistent_time_array, iter_array)

# Create the 3D surface plot
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Create surface
# surf = ax.scatter(T, I, truncation_error_values, cmap='viridis', 
#                        edgecolor='none', s=100, alpha=0.8, label='AutoDX')
# Wireframe with colored markers at data points
ax.plot_wireframe(T, I, truncation_error_values, color='gray', 
                  linewidth=0.5, alpha=0.3)
scatter = ax.scatter(T, I, truncation_error_values, c=truncation_error_values, 
                     cmap='viridis', s=50, alpha=1.0)
# surf2 = ax.plot_surface(T2, I2, truncation_error_values2, cmap='plasma', 
#                        edgecolor='none', alpha=0.8, label='Proj. Method')

# Make z-axis logarithmic
# ax.set_zscale('log')

# Reverse the x-axis
# ax.invert_xaxis()

# Labels and title
ax.set_xlabel('Time (seconds)', fontsize=12)
ax.set_ylabel('Iteration', fontsize=12)
ax.set_zlabel('Truncation error values', fontsize=12)
ax.legend()

# Add colorbar
fig.colorbar(scatter, ax=ax, shrink=0.5, aspect=5)
# fig.colorbar(surf2, ax=ax, shrink=0.5, aspect=5)

# Adjust viewing angle for better visualization
ax.view_init(elev=20, azim=45)

plt.tight_layout()
plt.savefig('error_values_evolution_autodx.png', dpi=300)
