import numpy as np
import optistep as opti
import matplotlib.pyplot as plt

# Import the twc equations
from examples.analytical_twc.twc_equations import *

# Import the twc_model
from compute_twc_derivatives import twc_model

# Define the scalar parameters
E = 2100000 # Pa
nu = 0.28 # -
ri = 10 # m
ro = 20 # m
pi = 10 # Pa
po = 1000 # Pa

# Define array for external pressure
po_array = np.array([0, 1, 10])

# Define the 1d mesh
r_points = np.linspace(10, 20, num=21, endpoint=True)
r_points_fea = np.linspace(10, 20, num=21, endpoint=True)

for idx, po in enumerate(po_array):

    # Initialize figure
    plt.figure(figsize=(3,3), dpi=300)

    # Define the parameter array
    PARAMS = np.array([E, nu, ri, ro, pi, po])

    # Solve with analytical 
    radial_displacement_array = radial_displacement(PARAMS)

    # Solve with Abaqus
    radial_displacement_FEA = twc_model(PARAMS)

    # Plot analytical 
    plt.plot(r_points, radial_displacement_array, 'k', label='Analytical')

    # Plot FEA
    plt.plot(r_points_fea, radial_displacement_FEA, 'r-', label='Abaqus')

    # Plot settings
    plt.legend()
    plt.xlabel('Radial cooordinate, $r$ [m]', fontsize=16)
    plt.ylabel('Radial displacement, $u_{r}(r)$ [m]', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'external_pressure_case_{idx}.png')
    plt.close()