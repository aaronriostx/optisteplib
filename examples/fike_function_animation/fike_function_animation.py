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
h_opt_GM, deriv_GM = opti.gill_murray(Fike_func, x, f0=f0, progress_data=True)
h_opt_ADX, deriv_ADX = opti.auto_dx(Fike_func, x, f0=f0, progress_data=True)
h_opt_PM, deriv_PM = opti.projection_method(Fike_func, x, f0=f0, progress_data=True)

# Define arbitrary step size array
step_size_array = np.array([np.logspace(-16, 0, num=200)])

# Initialize arrays
forward_fd_array = np.zeros((step_size_array.shape))
central_fd_array = np.zeros((step_size_array.shape))

# Compute finite differences at different step sizes
for idx, h in enumerate(step_size_array.flatten()):
    h = np.array([h])
    forward_fd_array[0][idx] = opti.jacobian(Fike_func, x, h, f0, method="forward")[0][0]
    central_fd_array[0][idx] = opti.jacobian(Fike_func, x, h, f0, method="central")[0][0]

# Compute the true derivative for reference
true_dfdx = dFike_dx(x)

# Compute the relative errors for each method
relative_error_forward = np.abs(true_dfdx - forward_fd_array) / np.abs(true_dfdx)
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
steps_GM, errors_GM = return_steps_and_errors(progress_GM, "forward", h_opt_GM, deriv_GM)
steps_ADX, errors_ADX = return_steps_and_errors(progress_ADX, "central", h_opt_ADX, deriv_ADX)
steps_PM, errors_PM = return_steps_and_errors(progress_PM, "central", h_opt_PM, deriv_PM)
print(steps_PM)

# Initialize figure
fig, ax = plt.subplots(figsize=(5,5), dpi=300)
ax.set_xlabel('x')
ax.set_ylabel('y')
props = dict(boxstyle='round', facecolor='white', alpha=0.7)

# Static data
ax.loglog(step_size_array[0,:], relative_error_forward[0,:], 'k', label='Forward', alpha=0.3)
ax.loglog(step_size_array[0,:], relative_error_central[0,:], 'r', label='Central', alpha=0.3)

# Shaders and text boxes
a = 10**(-5) 
b = 1
ax.axvspan(a, b, color='r', alpha=0.2, lw=0)

x = 10**(-1)
y = 10**(-3)
ax.text(x, y, 'Truncation Error', fontsize=11, bbox=props)

a = 10**(-5) 
b = 10**(-15)
ax.axvspan(a, b, color='b', alpha=0.2, lw=0)

x = 10**(-6)
ax.text(x, y, 'Roundoff Error', fontsize=11, bbox=props)

# Animated trails and points
# Curtis-Reid
(line1,) = ax.plot([], [], 'r-', lw=2)
(point1,) = ax.plot([], [], 'ro', markersize=8, label='Curtis-Reid')

# Gill-Murray
(line2,) = ax.plot([], [], 'k-', lw=2)
(point2,) = ax.plot([], [], 'kx', markersize=8, label='Gill-Murray')

# AutoDX
(line3,) = ax.plot([], [], 'r-', lw=2)
(point3,) = ax.plot([], [], 'rx', markersize=8, label='AutoDX')

# Projection Method
(line4,) = ax.plot([], [], 'r-', lw=2)
(point4,) = ax.plot([], [], 'rd', markersize=8, label='Proj. Method')

def init():
    for artist in [point1, point2, point3, point4]:
        artist.set_data([], [])
    return point1, point2, point3, point4

def update(frame):
    # Frame modulo each dataset length to keep looping smoothly
    i1 = frame % len(errors_CR)
    i2 = frame % len(errors_GM)
    i3 = frame % len(errors_ADX)
    i4 = frame % len(errors_PM)

    # line1.set_data(steps_CR[:i1], errors_CR[:i1])
    point1.set_data([steps_CR[i1]], [errors_CR[i1]])

    # line2.set_data(steps_GM[:i2], errors_GM[:i2])
    point2.set_data([steps_GM[i2]], [errors_GM[i2]])

    # line3.set_data(steps_ADX[:i3], errors_ADX[:i3])
    point3.set_data([steps_ADX[i3]], [errors_ADX[i3]])

    # line4.set_data(steps_PM[:i4], errors_PM[:i4])
    point4.set_data([steps_PM[i4]], [errors_PM[i4]])

    return point1, point2, point3, point4

    # return line1, point1, line2, point2, line3, point3, line4, point4

# Plot settings
ax.set_xlabel('Step size, h')
ax.set_ylabel('Relative error')
ax.invert_xaxis()
ax.set_xlim([1, 10**(-10)])
ax.set_ylim([10**(-12), 1])
ax.legend()
fig.tight_layout()

ani = FuncAnimation(
    fig,
    update,
    frames=max(len(steps_CR), len(steps_GM), len(steps_ADX), len(steps_PM)),
    init_func=init,
    interval=300,
    blit=False,
    repeat=True
)

# --- Save animation as GIF ---
writer = PillowWriter(fps=2)
ani.save("test.gif", writer=writer)
