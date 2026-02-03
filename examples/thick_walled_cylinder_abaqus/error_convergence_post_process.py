import numpy as np
import optistep as opti 
import matplotlib.pyplot as plt

from pathlib import Path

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


# # Read arbitrary step size data
# error_norm_10_percent = np.load("10_percent_progress_data.npz")['error_norms']
# error_norm_1_percent = np.load("1_percent_progress_data.npz")['error_norms']
# error_norm_point_1_percent = np.load("point_1_percent_progress_data.npz")['error_norms']
# arbitrary_f_calls = 2

# Initialize figure 1 
plt.figure(figsize=(7,4), dpi=300)
plt.grid(color='lightgray', linestyle='--', linewidth=0.3)

# Custom function for step sizes
def place_point_labels(f_calls, error_norms, h, color, shift_x=1e-16, shift_y=0.5, fs=7):
    for xi, yi, hi in zip(f_calls, error_norms, h):
        plt.text(xi+(xi*(shift_x)), yi-(yi*(shift_y)), f"{hi:1.1e} %", fontsize=fs, ha='center', va='top', color=color)
    return

# Plot arbitrary data
shift_factor_x = 0.50
shift_factor_y = 1/20

# plt.scatter(arbitrary_f_calls, error_norm_10_percent, marker='s', color="black", zorder=2)
# plt.text(arbitrary_f_calls*shift_factor_x, error_norm_10_percent*shift_factor_y, 'h=10%', fontsize=7)

# plt.scatter(arbitrary_f_calls, error_norm_1_percent, marker='s', color="black", zorder=2)
# plt.text(arbitrary_f_calls*shift_factor_x, error_norm_1_percent*shift_factor_y, 'h=1%', fontsize=7)

# plt.scatter(arbitrary_f_calls, error_norm_point_1_percent, marker='s', color="black", zorder=2)
# plt.text(arbitrary_f_calls*shift_factor_x, error_norm_point_1_percent*shift_factor_y, 'h=0.1%', fontsize=7)

# Plot data (AutoDX and Projection method)
plt.plot(f_calls_autodx, error_norm_autodx, 'o-', label='AutoDX', color='green')
place_point_labels(f_calls_autodx, error_norm_autodx, h_auto_dx, 'green',  shift_y=0.9, fs=9)

plt.plot(f_calls_projection_method, error_norm_projection_method, 'o-', label='Proj. Method', color='red')
place_point_labels(f_calls_projection_method, error_norm_projection_method, h_projection_method, 'red', shift_y=0.9, fs=9)

plt.yscale("log")
plt.xlabel("Function calls")
plt.ylabel(r"Normalized Truncation Error, $TE_{E}^{u_{r}}$ [%]")
plt.xlim([0, int(f_calls_autodx[-1] + 2)])
plt.xticks(range(1,int(f_calls_autodx[-1] + 2)))
plt.ylim([10**(-10), 10**(2)])
plt.legend()
plt.tight_layout()
plt.savefig('error_plot_twc_auto_dx_and_projection_method.png')
plt.close()

# New figure for Curtis-Reid
plt.figure(figsize=(5,3), dpi=300)
plt.grid(color='lightgray', linestyle='--', linewidth=0.3)
plt.plot(f_calls_curtis_reid, error_norm_curtis_reid, 'o-', label='Curtis-Reid', color='blue')
place_point_labels(f_calls_curtis_reid, error_norm_curtis_reid, h_curtis_reid, 'blue')
plt.yscale("log")
plt.xlabel("Function calls")
plt.ylabel(r"Normalized Truncation Error, $TE_{E}^{u_{r}}$ [%]")
plt.xlim([0, 15])
plt.xticks(range(1,15))
plt.ylim([10**(-10), 10**(2)])
plt.legend()
plt.tight_layout()
plt.savefig('error_plot_twc_curtis_reid.png')
plt.close()

# New figure for Gill-Murray
plt.figure(figsize=(5,3), dpi=300)
plt.grid(color='lightgray', linestyle='--', linewidth=0.3)
plt.plot(f_calls_gill_murray[-1:], error_norm_gill_murray[-1:], 'o-', label='Gill-Murray', color='purple')
place_point_labels(f_calls_gill_murray[-1:], error_norm_gill_murray[-1:], 
                   h_gill_murray[-1:], color='purple')
plt.yscale("log")
plt.xlabel("Function calls")
plt.ylabel(r"Normalized Truncation Error, $TE_{E}^{u_{r}}$ [%]")
plt.xlim([0, 15])
plt.xticks(range(1,15))
plt.ylim([10**(-10), 10**(2)])
plt.legend()
plt.tight_layout()
plt.savefig('error_plot_twc_gill_murray.png')
plt.close()

# New figure, all truncation errors shown in one plot
plt.figure(figsize=(7,4), dpi=300)
plt.grid(color='lightgray', linestyle='--', linewidth=0.3)
plt.plot(f_calls_curtis_reid, error_norm_curtis_reid, 'o-', label='Curtis-Reid', color='blue')
place_point_labels(f_calls_curtis_reid, error_norm_curtis_reid, h_curtis_reid, 'blue')
plt.plot(f_calls_gill_murray[-1:], error_norm_gill_murray[-1:], 'o-', label='Gill-Murray', color='purple')
place_point_labels(f_calls_gill_murray[-1:], error_norm_gill_murray[-1:], 
                   h_gill_murray[-1:], color='purple', shift_x=0.3)

plt.plot(f_calls_autodx, error_norm_autodx, 'o-', label='AutoDX', color='green')
place_point_labels(f_calls_autodx, error_norm_autodx, h_auto_dx, 'green', shift_y=0.6)

plt.plot(f_calls_projection_method, error_norm_projection_method, 'o-', label='Proj. Method', color='red')
place_point_labels(f_calls_projection_method, error_norm_projection_method,
                   h_projection_method, 'red', shift_x=0.29, shift_y=0)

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
