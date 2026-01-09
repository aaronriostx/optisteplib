import numpy as np
import optistep as opti

def my_func(X):
    X1, X2, X3, X4 = X
    Y = (2/3)*np.exp(X1+X2) - X4*np.sin(X3) + np.cos(X3)
    return Y

def dYdX3(X):
    X1, X2, X3, X4 = X
    Y =  -X4*np.cos(X3) - np.sin(X3)
    return Y

# Define the nominal input parameters
X = np.array([1, 1, 1, 1])

# Set perturbation_flags option. Only perturb X3 and return dY/dX3
pert_flags = np.array([0, 0, 1, 0])

# Compute optimal step size and sensitivities under user-requirements
h_opt_FULL, deriv_FULL = opti.curtis_reid(my_func, X, verbose=True)

# Compute optimal step size and sensitivities under user-requirements
h_opt_CR, deriv_CR = opti.curtis_reid(my_func, X,
                        perturbation_flags=pert_flags, verbose=True)

true_dYdX3 = dYdX3(X)
relative_error_full = (true_dYdX3 - deriv_FULL[2])/(true_dYdX3) * 100
relative_error_p_flags = (true_dYdX3 - deriv_CR[2])/(true_dYdX3) * 100

print(f'Rel. error [%] - FULL: {relative_error_full}')
print(f'Rel. error [%] - P_FLAG: {relative_error_full}')
