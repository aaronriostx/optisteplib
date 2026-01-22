import numpy as np
import optistep as opti
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import BoundaryNorm, ListedColormap

import math

# Function to truncate decimals
def truncate_decimals(x: float, n: int) -> float:
    factor = 10.0 ** n
    return math.trunc(x * factor) / factor

# Define function
def myfunc(x, num_accurate_decimals=None):
    y = np.sin(x[0])
    if num_accurate_decimals:
        y = truncate_decimals(y, num_accurate_decimals)
    return np.array([y])

# Define true derivative
def myfunc_prime(x, num_accurate_decimals=None):
    y = np.cos(x[0])
    if num_accurate_decimals:
        y = truncate_decimals(y, num_accurate_decimals)
    return np.array([y])

# Define evaluation point
X = np.array([1])

# Another study. A simple step size sweep and vary number of accurate decimal places
h_sweep = np.logspace(-12, 5, num=200)

max_decimal_places = 16
num_accurate_decimals_array = np.arange(1,(max_decimal_places + 1))

# Initalize figure
fig, ax = plt.subplots(figsize=(8, 5), dpi=200)

# Choose a colormap
cmap = cm.get_cmap('coolwarm')  # You can use 'plasma', 'coolwarm', 'jet', etc.
bounds = np.arange((max_decimal_places + 1))  # [0, 1, 2, ..., 16]
norm = BoundaryNorm(bounds, cmap.N)

# Loop
for i, num_a_d in enumerate(num_accurate_decimals_array):

    # Compute analytical dudE given a fixed number of accurate decimals
    f_prime_analytical = myfunc_prime(X)

    # Initial FD array
    f_prime_FD_array = []

    # Sweep through step sizes
    for h in h_sweep:
        h_input = np.ones(len(X))*h
        p_flags = np.zeros(len(X))
        p_flags[0] = 1
        f_kwargs = {
        'num_accurate_decimals': num_a_d}

        # Compute FD given a fixed number of accurate decimals and append
        f_prime_FD = opti.jacobian(myfunc, X, h_input, perturbation_flags=p_flags, **f_kwargs)[0]
        f_prime_FD_array.append(f_prime_FD)
    
    # Compute relative error [%]
    relative_error = (np.abs(f_prime_analytical - f_prime_FD_array)/np.abs(f_prime_analytical))*100

    # Set line color
    color = cmap(norm(i))

    # Plot data
    plt.plot(h_sweep, relative_error, color=color, label=f'Num. of accurate decimals: {num_a_d}')

# Plot settings

# Add colorbar
sm = cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])  # Required for the colorbar to work
cbar = plt.colorbar(sm, ax=ax, boundaries=bounds, ticks=np.arange(16))
cbar.set_label('Num. of accurate decimals', rotation=270, labelpad=20)

plt.xlabel('h')
plt.ylabel('Relative error [%]')
plt.xscale("log")
plt.yscale("log")
plt.xlim([10**(-10), 10**(2)])
plt.gca().invert_xaxis()
plt.tight_layout()
plt.grid()
plt.show()