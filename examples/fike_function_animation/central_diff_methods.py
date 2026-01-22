import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

import optistep as opti

def Fike_func(x):
    return np.exp(x)/np.sqrt(np.sin(x)**3 + np.cos(x)**3)

def dFike_dx(x):
    numerator = np.exp(x) * (
        2 * (np.sin(x)**3 + np.cos(x)**3)
        - 3 * (np.sin(x)**2 * np.cos(x) - np.cos(x)**2 * np.sin(x))
    )
    denominator = 2 * (np.sin(x)**3 + np.cos(x)**3)**(3/2)
    return numerator / denominator

x = np.array([1])

f0 = Fike_func(x)

# Run optistep
h_opt_CR, deriv_CR = opti.curtis_reid(Fike_func, x, f0=f0, progress_data=True)
h_opt_ADX, deriv_ADX = opti.auto_dx(Fike_func, x, f0=f0, progress_data=True)
h_opt_PM, deriv_PM = opti.projection_method(Fike_func, x, f0=f0, progress_data=True)

# Define arbitrary step size array
step_size_array = np.array([np.logspace(-16, 0, num=200)])

# Initialize arrays
central_fd_array = np.zeros((step_size_array.shape))

# Compute finite differences at different step sizes
for idx, h in enumerate(step_size_array.flatten()):
    h = np.array([h])
    central_fd_array[0][idx] = opti.jacobian(Fike_func, x, h, f0, method="central")

# Compute the true derivative for reference
true_dfdx = dFike_dx(x)

# Compute the relative errors for each method
relative_error_central = np.abs(true_dfdx - central_fd_array) / np.abs(true_dfdx)

# Load the progression data
progress_CR = np.load('curtis_reid_progress_data.npz')
progress_GM = np.load('gill_murray_progress_data.npz')
progress_ADX= np.load('autodx_progress_data.npz')
progress_PM = np.load('projection_method_progress_data.npz')

# Compute relative errors from progression data
def return_steps_and_errors(np_data, method, h_opt, deriv_opt):
    step_sizes = np_data['h']
    relative_error_fd = np.zeros(len(step_sizes))
    for idx, h in enumerate(step_sizes):
        h = np.array([h])
        deriv = opti.jacobian(Fike_func, x, h, method=method)
        relative_error_fd[idx] = np.abs(true_dfdx - deriv) / np.abs(true_dfdx)

    # Append
    last_error = np.abs(true_dfdx - deriv_opt) / np.abs(true_dfdx)
    step_sizes = np.append(step_sizes, h_opt)
    relative_error_fd = np.append(relative_error_fd, last_error)
    return step_sizes, relative_error_fd

steps_CR, errors_CR = return_steps_and_errors(progress_CR, "central", h_opt_CR, deriv_CR)
steps_ADX, errors_ADX = return_steps_and_errors(progress_ADX, "central", h_opt_ADX, deriv_ADX)
steps_PM, errors_PM = return_steps_and_errors(progress_PM, "central", h_opt_PM, deriv_PM)

# Initialize figure
fig, ax = plt.subplots(figsize=(5,5), dpi=300)
ax.set_xlabel('x')
ax.set_ylabel('y')
props = dict(boxstyle='round', facecolor='white', alpha=0.7)

# Static data
ax.loglog(step_size_array[0,:], relative_error_central[0,:], 'r', alpha=0.3)

# Shaders and text boxes
a = 10**(-5) 
b = 1
ax.axvspan(a, b, color='r', alpha=0.2, lw=0)

x = 10**(-1)
y = 10**(-6)
ax.text(x, y, 'Truncation Error', fontsize=12, bbox=props)

a = 10**(-5) 
b = 10**(-15)
ax.axvspan(a, b, color='b', alpha=0.2, lw=0)

x = 10**(-6)
ax.text(x, y, 'Roundoff Error', fontsize=12, bbox=props)

# Plot OptiStep data
plt.plot(h_opt_CR, errors_CR[-1], 'ro', markersize=8, label='Curtis-Reid')
plt.plot(h_opt_ADX, errors_ADX[-1], 'rx', markersize=8, label='AutoDX')
plt.plot(h_opt_PM, errors_PM[-1], 'rd', markersize=8, label='Proj. Method')

# Plot settings
ax.set_xlabel('Step size, h', fontsize=18)
ax.set_ylabel('Relative error', fontsize=18)
ax.tick_params(labelsize=14)  # For all ticks
ax.invert_xaxis()
ax.set_xlim([1, 10**(-10)])
ax.set_ylim([10**(-12), 1])
ax.legend(fontsize=16)
fig.tight_layout()
plt.savefig('central_methods.png', dpi=300)
