import numpy as np
import optistep as opti

# Let's try the twc problem

def radial_displacement(PARAMS):

    # Define model parameters
    E = 2100000
    nu = 0.28
    ri = 1
    ro = 2
    pi = 10
    po = 1000
    E = PARAMS[0]
    nu = PARAMS[1]
    ri = PARAMS[2]
    ro = PARAMS[3]
    pi = PARAMS[4]
    po = PARAMS[5]

    # Define the 1d mesh
    r_points = np.linspace(ri, ro, num=10)

    # Compute radial displacement
    A = (ri**2 * ro**2 * (po-pi))/(ro**2 - ri**2)
    B = ((ri**2 * pi) * (ro**2 * po))/(ro**2 - ri**2)
    term1 = (r_points*(1+nu))/E
    term2 = (1-(2*nu))*B
    term3 = A/(r_points**2)
    u_r = term1*(term2 - term3)
    return u_r

# Define the scalar parameters
E = 2100000
nu = 0.28
ri = 1
ro = 2
pi = 10
po = 1000

# Store input parameters in array
PARAMS = np.array([E, nu, ri, ro, pi, po])

h_opt, deriv = opti.curtis_reid(radial_displacement, PARAMS, verbose=True)
print(f'Optimal step size: {h_opt}')
print(f'Derivative: {deriv}')

h_opt, deriv = opti.gill_murray(radial_displacement, PARAMS, verbose=True, max_function_calls=1e5)
print(f'Optimal step size: {h_opt}')
print(f'Derivative: {deriv}')

h_opt, deriv = opti.auto_dx(radial_displacement, PARAMS, verbose=True)
print(f'Optimal step size: {h_opt}')
print(f'Derivative: {deriv}')

perturbation_flags = np.zeros(len(PARAMS))
perturbation_flags[0] = 1
perturbation_flags[3] = 1
h_opt, deriv = opti.projection_method(radial_displacement, PARAMS, verbose=True, perturbation_flags=perturbation_flags)
print(f'Optimal step size: {h_opt}')
print(f'Derivative: {deriv}')