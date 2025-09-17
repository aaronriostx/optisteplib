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