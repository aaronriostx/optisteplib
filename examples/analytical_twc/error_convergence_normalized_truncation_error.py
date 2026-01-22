import numpy as np
import optistep as opti 
import matplotlib.pyplot as plt

from twc_equations import *
from pathlib import Path

E = 2100000
nu = 0.28
ri = 10
ro = 20
pi = 10
po = 1000

PARAMS = np.array([E, nu, ri, ro, pi, po])
p_flags = np.zeros(len(PARAMS))
p_flags[0] = 1
print(p_flags)

# Optional: get specific points
specific_points = [0]

# Compute nominal
f0 = radial_displacement(PARAMS)

# Curtis-Reid
p_flags = np.zeros(len(PARAMS))
p_flags[0] = 1
h_opt, deriv = opti.curtis_reid(radial_displacement, PARAMS, 
                              verbose=True, f0=f0, progress_data=True, perturbation_flags=p_flags, p_norm_order=np.inf)

# Gill-Murray
p_flags = np.zeros(len(PARAMS))
p_flags[0] = 1
h_opt, deriv = opti.gill_murray(radial_displacement, PARAMS, 
                              verbose=True, f0=f0, progress_data=True, perturbation_flags=p_flags, p_norm_order=np.inf)


# AutoDX (Central)
p_flags = np.zeros(len(PARAMS))
p_flags[0] = 1
h_opt, deriv = opti.auto_dx(radial_displacement, PARAMS,
                          verbose=True, eps=1e-3, f0=f0, progress_data=True, perturbation_flags=p_flags, p_norm_order=np.inf)


# Projection Method (Central)
p_flags = np.zeros(len(PARAMS))
p_flags[0] = 1
h_opt, deriv = opti.projection_method(radial_displacement, PARAMS,
                          verbose=True, f0=f0, progress_data=True, perturbation_flags=p_flags, p_norm_order=np.inf)




# Read data. Lets just look at truncation errors
curtis_reid_error_history = np.load('curtis_reid_progress_data.npz')
f_calls_curtis_reid, error_norm_curtis_reid, h_curtis_reid = curtis_reid_error_history['f_calls'], curtis_reid_error_history['epsilon_t'], curtis_reid_error_history['h']

gill_murray_error_history = np.load('gill_murray_progress_data.npz')
f_calls_gill_murray, error_norm_gill_murray, h_gill_murray = gill_murray_error_history['f_calls'], gill_murray_error_history['TE'], gill_murray_error_history['h']

auto_dx_error_history = np.load('autodx_progress_data.npz')
f_calls_autodx, error_norm_autodx, h_auto_dx = auto_dx_error_history['f_calls'], auto_dx_error_history['TE'], auto_dx_error_history['h']

projection_method_error_history = np.load('projection_method_progress_data.npz')
f_calls_projection_method, error_norm_projection_method, h_projection_method  = projection_method_error_history['f_calls'], projection_method_error_history['TE'], projection_method_error_history['h']

# Now let's nondimensionalize the errors and make it into a percentage
E = 2100000 # MPa
ur_abs_max = 0.0116 # m
error_norm_curtis_reid = error_norm_curtis_reid[:,0]*(E/ur_abs_max)*100
error_norm_gill_murray = error_norm_gill_murray[:,0]*(E/ur_abs_max)*100
error_norm_autodx = error_norm_autodx[:,0]*(E/ur_abs_max)*100
error_norm_projection_method = error_norm_projection_method[:,0]*(E/ur_abs_max)*100
print(error_norm_curtis_reid)
print(error_norm_gill_murray)
print(error_norm_autodx)
print(error_norm_projection_method)

# Lets make the step sizes relative and in percentage
h_curtis_reid = 100*(1/E)*h_curtis_reid[:, 0]
h_gill_murray = 100*(1/E)*h_gill_murray[:, 0] # temporary fix
h_auto_dx = 100*(1/E)*h_auto_dx[:, 0] # temporary fix
h_projection_method = 100*(1/E)*h_projection_method[:, 0] # temporary fix
print(h_curtis_reid)
print(h_gill_murray)
print(h_auto_dx)
print(h_projection_method)

# Custom function for step sizes
def place_point_labels(f_calls, error_norms, h, color, shift_x=1e-16, shift_y=0.5, fs=7):
    for xi, yi, hi in zip(f_calls, error_norms, h):
        plt.text(xi+(xi*(shift_x)), yi-(yi*(shift_y)), f"{hi:1.1e} %", fontsize=fs, ha='center', va='top', color=color)
    return

# Plot arbitrary data
shift_factor_x = 0.50
shift_factor_y = 1/20

# New figure, all truncation errors shown in one plot
plt.figure(figsize=(7,4), dpi=300)
plt.grid(color='lightgray', linestyle='--', linewidth=0.3)

plt.plot(f_calls_curtis_reid, error_norm_curtis_reid, 'o-', label='Curtis-Reid', color='blue')
place_point_labels(f_calls_curtis_reid, error_norm_curtis_reid, h_curtis_reid, 'blue', shift_x=0.12, shift_y=0.55, fs=6.5)

plt.plot(f_calls_gill_murray[-1:], error_norm_gill_murray[-1:], 'o-', label='Gill-Murray', color='purple')
place_point_labels(f_calls_gill_murray[-1:], error_norm_gill_murray[-1:], 
                   h_gill_murray[-1:], color='purple', shift_x=0.2, shift_y=0.3)

plt.plot(f_calls_autodx, error_norm_autodx, 'o-', label='AutoDX', color='green')
place_point_labels(f_calls_autodx, error_norm_autodx, h_auto_dx, 'green', shift_x=-0.1, shift_y=0.6)

plt.plot(f_calls_projection_method, error_norm_projection_method, 'o-', label='Proj. Method', color='red')
place_point_labels(f_calls_projection_method, error_norm_projection_method,
                   h_projection_method, 'red', shift_x=-0.1, shift_y=0.5)

plt.yscale("log")
plt.xlabel("Function calls", fontsize=13)
plt.ylabel(r"Normalized Truncation Error, $TE_{E}^{u_{r}}$ [%]", fontsize=13)
plt.xlim([0, int(f_calls_autodx[-1] + 2)])
plt.xticks(range(1,int(f_calls_autodx[-1] + 2)))
plt.ylim([10**(-10), 10**(2)])
plt.legend()
plt.tight_layout()
plt.savefig('error_plot_twc_all_methods.png')
plt.close()






# plt.figure(figsize=(5,3), dpi=300)
# plt.grid(color='lightgray', linestyle='--', linewidth=0.3)

# shift_factor_x = 0.50
# shift_factor_y = 1/20
# plt.scatter(arbitrary_f_calls_10_percent, error_norm_10_percent, marker='s', color="black", zorder=2)
# plt.text(arbitrary_f_calls_10_percent*shift_factor_x, error_norm_10_percent*shift_factor_y, 'h=10%', fontsize=7)

# plt.scatter(arbitrary_f_calls_1_percent, error_norm_1_percent, marker='s', color="black", zorder=2)
# plt.text(arbitrary_f_calls_1_percent*shift_factor_x, error_norm_1_percent*shift_factor_y, 'h=1%', fontsize=7)

# plt.scatter(arbitrary_f_calls_point1_percent, error_norm_point1_percent, marker='s', color="black", zorder=2)
# plt.text(arbitrary_f_calls_point1_percent*shift_factor_x, error_norm_point1_percent*shift_factor_y, 'h=0.1%', fontsize=7)

# def place_point_labels(f_calls, error_norms, h, color, shift_x=1e-16, shift_y=0.5, fs=6):
#     for xi, yi, hi in zip(f_calls, error_norms, h):
#         plt.text(xi+(xi*(shift_x)), yi-(yi*(shift_y)), f"{hi:1.1e} %", fontsize=fs, ha='center', va='top', color=color)
#     return

# plt.plot(f_calls_curtis_reid, error_norm_curtis_reid, 'o-', label='Curtis-Reid', color='blue')
# place_point_labels(f_calls_curtis_reid, error_norm_curtis_reid, h_curtis_reid, 'blue', shift_x=0.1, shift_y=0.6)

# plt.plot(f_calls_gill_murray[-1:], error_norm_gill_murray[-1:], 'o-', label='Gill-Murray', color='purple')
# place_point_labels(f_calls_gill_murray[-1:], error_norm_gill_murray[-1:], h_gill_murray[-1:], color='purple', shift_x=0.22, shift_y=0)

# plt.plot(f_calls_autodx, error_norm_autodx, 'o-', label='AutoDX', color='green')
# place_point_labels(f_calls_autodx, error_norm_autodx, h_auto_dx, 'green')

# plt.plot(f_calls_projection_method, error_norm_projection_method, 'o-', label='Proj. Method', color='red')
# place_point_labels(f_calls_projection_method, error_norm_projection_method, h_projection_method, 'red', shift_x=-0.11, shift_y=0.6)

# plt.yscale("log")
# plt.xlabel("Function calls")
# if specific_points is None:
#     plt.ylabel(r"Error norm $|| \mathbf{E} ||_{\mathbf{u_{r}},E}$ [%]")
# else:
#     plt.ylabel("Relative Error [%]")
# plt.xlim([0, 20])
# plt.xticks(range(1,20))
# plt.ylim([10**(-10), 10**(2)])
# plt.legend()
# plt.tight_layout()
# plt.savefig('error_plot_twc.png')
