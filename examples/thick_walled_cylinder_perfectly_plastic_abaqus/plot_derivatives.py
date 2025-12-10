import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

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

# import numpy as np
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D

# # Your data setup
# iterations = 5
# time_points = 10

# iteration_nums = np.arange(1, iterations + 1)
# time = np.linspace(0, 1, time_points)

# # Swap the order: Iteration on x-axis, Time on y-axis
# I, T = np.meshgrid(iteration_nums, time)

# # Your error values - shape: (5 iterations, 10 time points)
# error_values = np.random.rand(iterations, time_points) * 10 + 0.1

# # Create the 3D plot
# fig = plt.figure(figsize=(12, 8))
# ax = fig.add_subplot(111, projection='3d')

# # Plot lines for each iteration (error vs. time)
# for i in range(iterations):
#     ax.plot(iteration_nums[i] * np.ones(time_points), 
#             time, 
#             error_values[i, :], 
#             color='blue', linewidth=2, alpha=0.8)
    
# wire = ax.plot_wireframe(I, T, error_values.T, color='black',
#                          linewidth=1.0, alpha=0.1)

# ax.set_xlabel('Iteration', fontsize=12)
# ax.set_ylabel('Time (seconds)', fontsize=12)
# ax.set_zlabel('Error Value', fontsize=12)
# ax.set_title('Error vs Time for Each Iteration', fontsize=14)

# ax.view_init(elev=20, azim=45)

# plt.tight_layout()
# plt.show()
