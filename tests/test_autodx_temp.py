import numpy as np
import steppy as sp

# Define evaluation point and a simple scalar function
X = np.array([1])

def simple_func(X):
    return np.sin(X[0]**2)*np.exp(X[0])

def multivalued_func(X):
    return np.array([np.sin(X[0]**2)*np.exp(X[0]), np.sin(X[0]**3)])

X_mult = np.array([1, 1])
def multivariate_func(X):
    return np.array([np.sin(X[0]**2)*np.exp(X[0]), np.sin(X[1]**2)*np.exp(X[1])])

h_opt, deriv = sp.auto_dx(simple_func, X, verbose=True)
print(f'Optimal step size: {h_opt}')
print(f'Derivative: {deriv}')

h_opt, deriv = sp.auto_dx(multivalued_func, X, verbose=True)
print(f'Optimal step size: {h_opt}')
print(f'Derivative: {deriv}')

h_opt, deriv = sp.auto_dx(multivariate_func, X_mult, verbose=True)
print(f'Optimal step size: {h_opt}')
print(f'Derivative: {deriv}')

# Let's try the twc problem
   # Define the function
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

h_opt, deriv = sp.auto_dx(radial_displacement, PARAMS)
print(f'Optimal step size: {h_opt}')
print(f'Derivative: {deriv}')
