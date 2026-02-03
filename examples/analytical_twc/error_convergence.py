import numpy as np
import optistep as opti 
import matplotlib.pyplot as plt

from twc_equations import *
from pathlib import Path

def arbitrary_error_norm(percentage, specific_points=None):

    # Nominal evaluation
    f0 = radial_displacement(PARAMS)
    radial_displacement.reset_calls()
    arbitrary_h = E*percentage*np.ones(len(PARAMS))
    arbitrary_deriv = opti.jacobian(radial_displacement, PARAMS, arbitrary_h, f0=f0, perturbation_flags=p_flags, method="central")[0, :]
    arbitrary_f_calls = radial_displacement.calls

    # Compute relative error and error norm
    rel_error = np.abs(arbitrary_deriv - dudE_true)/np.abs(dudE_true)
    if specific_points is not None:
        # Get the relative error from specific locations
        rel_error = rel_error[specific_points]
    error_norm = np.linalg.norm(rel_error, ord=2)*100
    return arbitrary_f_calls, error_norm

def generate_error_norm_array(npz_filename, module, reference_array, parameter_index=0, f0=None, specific_points=None):

    p_flags = np.zeros(len(PARAMS))
    p_flags[0] = 1

    h_opt, deriv = module(radial_displacement,
                            PARAMS, perturbation_flags=p_flags,
                            verbose=True, progress_data=True,
                            progress_filename=npz_filename, f0=f0)
    
    data = np.load(npz_filename)
    deriv_history = data['deriv'][:, parameter_index, :]
    print(deriv_history[0])
    f_call_history = data['f_calls']
    h_history = data['h'][:,0] # All rows and the first column
    h_history = np.array(h_history)
    print(h_history)

    # Format the step size into a relative step size of E and make it into a percentage
    h_history = (1/PARAMS[0])*h_history*100 

    print(h_history)
    error_norm = []

    for deriv in deriv_history:
        rel_error = np.abs(deriv - reference_array)/np.abs(reference_array)
        if specific_points is not None:
            # Get the relative error from specific locations
            rel_error = rel_error[specific_points]
        error_norm.append(np.linalg.norm(rel_error, ord=2)*100)

    return f_call_history, error_norm, h_history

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

# Compute true derivative profile
dudE_true = dudE_analytical(PARAMS)

# Compute error norm based off arbitrary step size
radial_displacement = opti.call_counter(radial_displacement)
percent = [0.1, 0.01, 0.001]

# Optional: get specific points
specific_points = [0]

arbitrary_f_calls_10_percent, error_norm_10_percent = arbitrary_error_norm(percent[0], specific_points=specific_points)

arbitrary_f_calls_1_percent, error_norm_1_percent = arbitrary_error_norm(percent[1], specific_points=specific_points)

arbitrary_f_calls_point1_percent, error_norm_point1_percent = arbitrary_error_norm(percent[2], specific_points=specific_points)

print(error_norm_10_percent)
print(error_norm_1_percent)
print(error_norm_point1_percent)

# Compute nominal
f0 = radial_displacement(PARAMS)

# Curtis-Reid
npz_filename = "curtis_reid_progress_data.npz"
module = opti.curtis_reid
f_calls_curtis_reid, error_norm_curtis_reid, h_curtis_reid = generate_error_norm_array(npz_filename, module, reference_array=dudE_true, f0=f0, specific_points=specific_points)

# Gill-Murray
npz_filename = "gill_murray_progress_data.npz"
module = opti.gill_murray
f_calls_gill_murray, error_norm_gill_murray, h_gill_murray = generate_error_norm_array(npz_filename, module, reference_array=dudE_true, f0=f0, specific_points=specific_points)
print(error_norm_gill_murray)

# AutoDX (Central)
npz_filename = "autodx_progress_data.npz"
module = opti.auto_dx
f_calls_autodx, error_norm_autodx, h_auto_dx = generate_error_norm_array(npz_filename, module, reference_array=dudE_true, f0=f0, specific_points=specific_points)

# Projection Method (Central)
npz_filename = "projection_method_progress_data.npz"
module = opti.projection_method
f_calls_projection_method, error_norm_projection_method, h_projection_method = generate_error_norm_array(npz_filename, module, reference_array=dudE_true, f0=f0, specific_points=specific_points)
print(error_norm_projection_method)
plt.figure(figsize=(5,3), dpi=300)
plt.grid(color='lightgray', linestyle='--', linewidth=0.3)

shift_factor_x = 0.50
shift_factor_y = 1/20
plt.scatter(arbitrary_f_calls_10_percent, error_norm_10_percent, marker='s', color="black", zorder=2)
plt.text(arbitrary_f_calls_10_percent*shift_factor_x, error_norm_10_percent*shift_factor_y, 'h=10%', fontsize=7)

plt.scatter(arbitrary_f_calls_1_percent, error_norm_1_percent, marker='s', color="black", zorder=2)
plt.text(arbitrary_f_calls_1_percent*shift_factor_x, error_norm_1_percent*shift_factor_y, 'h=1%', fontsize=7)

plt.scatter(arbitrary_f_calls_point1_percent, error_norm_point1_percent, marker='s', color="black", zorder=2)
plt.text(arbitrary_f_calls_point1_percent*shift_factor_x, error_norm_point1_percent*shift_factor_y, 'h=0.1%', fontsize=7)

def place_point_labels(f_calls, error_norms, h, color, shift_x=1e-16, shift_y=0.5, fs=6):
    for xi, yi, hi in zip(f_calls, error_norms, h):
        plt.text(xi+(xi*(shift_x)), yi-(yi*(shift_y)), f"{hi:1.1e} %", fontsize=fs, ha='center', va='top', color=color)
    return

plt.plot(f_calls_curtis_reid, error_norm_curtis_reid, 'o-', label='Curtis-Reid', color='blue')
place_point_labels(f_calls_curtis_reid, error_norm_curtis_reid, h_curtis_reid, 'blue', shift_x=0.1, shift_y=0.6)

<<<<<<< Updated upstream
plt.plot(f_calls_gill_murray[-1:], error_norm_gill_murray[-1:], 'o-', label='Gill-Murray', color='purple')
=======
plt.plot(f_calls_gill_murray[-1], error_norm_gill_murray[-1], 'o-', label='Gill-Murray', color='purple')
>>>>>>> Stashed changes
place_point_labels(f_calls_gill_murray[-1:], error_norm_gill_murray[-1:], h_gill_murray[-1:], color='purple', shift_x=0.22, shift_y=0)

plt.plot(f_calls_autodx, error_norm_autodx, 'o-', label='AutoDX', color='green')
place_point_labels(f_calls_autodx, error_norm_autodx, h_auto_dx, 'green')

plt.plot(f_calls_projection_method, error_norm_projection_method, 'o-', label='Proj. Method', color='red')
place_point_labels(f_calls_projection_method, error_norm_projection_method, h_projection_method, 'red', shift_x=-0.11, shift_y=0.6)

plt.yscale("log")
plt.xlabel("Function calls")
if specific_points is None:
    plt.ylabel(r"Error norm $|| \mathbf{E} ||_{\mathbf{u_{r}},E}$ [%]")
else:
    plt.ylabel("Relative Error [%]")
plt.xlim([0, 20])
plt.xticks(range(1,20))
plt.ylim([10**(-10), 10**(2)])
plt.legend()
plt.tight_layout()
plt.savefig('error_plot_twc.png')
