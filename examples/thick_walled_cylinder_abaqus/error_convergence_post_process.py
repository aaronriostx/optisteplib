import numpy as np
import optistep as opti 
import matplotlib.pyplot as plt

from pathlib import Path

# Read data
curtis_reid_error_history = np.load('curtis_reid_error_history.npz')
f_calls_curtis_reid, error_norm_curtis_reid, h_curtis_reid = curtis_reid_error_history['f_calls'], curtis_reid_error_history['error_norms'], curtis_reid_error_history['h']

gill_murray_error_history = np.load('gill_murray_error_history.npz')
f_calls_gill_murray, error_norm_gill_murray, h_gill_murray = gill_murray_error_history['f_calls'], gill_murray_error_history['error_norms'], gill_murray_error_history['h']

auto_dx_error_history = np.load('auto_dx_error_history.npz')
f_calls_autodx, error_norm_autodx, h_auto_dx = auto_dx_error_history['f_calls'], auto_dx_error_history['error_norms'], auto_dx_error_history['h']

projection_method_error_history = np.load('projection_method_error_history.npz')
f_calls_projection_method, error_norm_projection_method, h_projection_method  = projection_method_error_history['f_calls'], projection_method_error_history['error_norms'], projection_method_error_history['h']

# Initialize figure
plt.figure(figsize=(5,3), dpi=300)
plt.grid(color='lightgray', linestyle='--', linewidth=0.3)

# Custom function for step sizes
def place_point_labels(f_calls, error_norms, h, color, shift_x=1e-16, shift_y=0.5, fs=7):
    for xi, yi, hi in zip(f_calls, error_norms, h):
        plt.text(xi+(xi*(shift_x)), yi-(yi*(shift_y)), f"{hi:1.0e} %", fontsize=fs, ha='center', va='top', color=color)
    return

# Plot data
plt.plot(f_calls_curtis_reid, error_norm_curtis_reid, 'o-', label='Curtis-Reid', color='blue')
place_point_labels(f_calls_curtis_reid, error_norm_curtis_reid, h_curtis_reid, 'blue', shift_x=0.1)

plt.plot(f_calls_gill_murray[1:], error_norm_gill_murray[1:], 'o-', label='Gill-Murray', color='purple')
place_point_labels(f_calls_gill_murray[1:], error_norm_gill_murray[1:], h_gill_murray[1:], color='purple', shift_x=0.22, shift_y=0)

plt.plot(f_calls_autodx, error_norm_autodx, 'o-', label='AutoDX', color='green')
place_point_labels(f_calls_autodx, error_norm_autodx, h_auto_dx, 'green')

plt.plot(f_calls_projection_method, error_norm_projection_method, 'o-', label='Proj. Method', color='red')
place_point_labels(f_calls_projection_method, error_norm_projection_method, h_projection_method, 'red', shift_x=0.25, shift_y=0.1)

plt.yscale("log")
plt.xlabel("Function calls")
plt.ylabel(r"Error norm $|| \mathbf{E} ||_{\mathbf{u_{r}},E}$ [%]")
plt.xlim([0, 20])
plt.xticks(range(1,20))
plt.ylim([10**(-10), 10**(4)])
plt.legend()
plt.tight_layout()
plt.savefig('error_plot_twc.png')