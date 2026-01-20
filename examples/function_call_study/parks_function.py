import numpy as np
import optistep as opti
import matplotlib.pyplot as plt

def my_func(X):
    X1, X2, X3, X4 = X
    Y = (2/3)*np.exp(X1+X2) - X4*np.sin(X3) + np.cos(X3)
    return Y

def dYdX1(X):
    X1, X2, X3, X4 = X
    Y =  (2/3)*np.exp(X1+X2)
    return Y

def dYdX2(X):
    X1, X2, X3, X4 = X
    Y =  (2/3)*np.exp(X1+X2)
    return Y

def dYdX3(X):
    X1, X2, X3, X4 = X
    Y =  -X4*np.cos(X3) - np.sin(X3)
    return Y

def dYdX4(X):
    X1, X2, X3, X4 = X
    Y =  -np.sin(X3)
    return Y

# Define the nominal input parameters
X = np.array([1, 1, 1, 1])

# Set perturbation_flags option. Only perturb X3 and return dY/dX3
pert_flags = np.array([1, 0, 0, 1])

# Compute optimal step size and sensitivities under user-requirements
h_opt_FULL, deriv_FULL = opti.curtis_reid(my_func, X, verbose=True)

# Compute optimal step size and sensitivities under user-requirements
h_opt_CR, deriv_CR = opti.curtis_reid(my_func, X,
                        perturbation_flags=pert_flags, verbose=True)
 
# True derivative modules
true_deriv_modules = [dYdX1, dYdX2, dYdX3, dYdX4]
relative_error_full = np.zeros(4)
relative_error_p_flags = np.zeros(4)

for idx, module in enumerate(true_deriv_modules):
    true_deriv = module(X)
    relative_error_full[idx]= np.abs((true_deriv - deriv_FULL[idx])/(true_deriv)) * 100
    relative_error_p_flags[idx] = np.abs((true_deriv - deriv_CR[idx])/(true_deriv)) * 100

print(f'Rel. error [%] - FULL: {relative_error_full}')
print(f'Rel. error [%] - P_FLAG: {relative_error_p_flags}')

# Error estimate figure for each method
pert_flags = np.array([1, 0, 0, 0])
h_opt_CR, deriv_CR = opti.curtis_reid(my_func, X, 
                                      perturbation_flags=pert_flags,
                                      progress_data=True)
h_opt_GM, deriv_GM = opti.gill_murray(my_func, X,
                                      perturbation_flags=pert_flags,
                                      progress_data=True)
h_opt_ADX, deriv_ADX = opti.auto_dx(my_func, X,
                                    perturbation_flags=pert_flags,
                                    progress_data=True)
h_opt_CR, deriv_CR = opti.projection_method(my_func, X,
                                            perturbation_flags=pert_flags,
                                            progress_data=True)

# Read data. Lets just look at truncation errors
curtis_reid_error_history = np.load('curtis_reid_progress_data.npz')
f_calls_curtis_reid, error_norm_curtis_reid, h_curtis_reid = curtis_reid_error_history['f_calls'], curtis_reid_error_history['epsilon_t'], curtis_reid_error_history['h']

gill_murray_error_history = np.load('gill_murray_progress_data.npz')
f_calls_gill_murray, error_norm_gill_murray, h_gill_murray = gill_murray_error_history['f_calls'], gill_murray_error_history['TE'], gill_murray_error_history['h']

auto_dx_error_history = np.load('autodx_progress_data.npz')
f_calls_autodx, error_norm_autodx, h_auto_dx = auto_dx_error_history['f_calls'], auto_dx_error_history['TE'], auto_dx_error_history['h']

projection_method_error_history = np.load('projection_method_progress_data.npz')
f_calls_projection_method, error_norm_projection_method, h_projection_method  = projection_method_error_history['f_calls'], projection_method_error_history['TE'], projection_method_error_history['h']

# Now let's nondimensionalize the errors and make it into a percentage
index_of_interest = 0
X4 = X[index_of_interest]
f0 = my_func(X)

error_norm_curtis_reid = error_norm_curtis_reid[:,index_of_interest]*(X4/f0)*100
error_norm_gill_murray = error_norm_gill_murray[:,index_of_interest]*(X4/f0)*100
error_norm_autodx = error_norm_autodx[:, index_of_interest]*(X4/f0)*100
error_norm_projection_method = error_norm_projection_method[:, index_of_interest]*(X4/f0)*100

print(error_norm_curtis_reid)
print(error_norm_gill_murray)
print(error_norm_autodx)
print(error_norm_projection_method)

# Lets make the step sizes relative and in percentage
h_curtis_reid = 100*(1/X4)*h_curtis_reid[:, index_of_interest]
h_gill_murray = 100*(1/X4)*h_gill_murray[:, index_of_interest] # temporary fix
h_auto_dx = 100*(1/X4)*h_auto_dx[:, index_of_interest] # temporary fix
h_projection_method = 100*(1/X4)*h_projection_method[:, index_of_interest] # temporary fix

print(h_curtis_reid)
print(h_gill_murray)
print(h_auto_dx)
print(h_projection_method)

# Custom function for step sizes
def place_point_labels(f_calls, error_norms, h, color, shift_x=1e-16, shift_y=0.5, fs=7):
    for xi, yi, hi in zip(f_calls, error_norms, h):
        plt.text(xi+(xi*(shift_x)), yi-(yi*(shift_y)), f"{hi:1.1e} %", fontsize=fs, ha='center', va='top', color=color)
    return

# Plot arbitrary data
shift_factor_x = 0.50
shift_factor_y = 1/20

# New figure, all truncation errors shown in one plot
plt.figure(figsize=(7,4), dpi=300)
plt.grid(color='lightgray', linestyle='--', linewidth=0.3)

plt.plot(f_calls_curtis_reid, error_norm_curtis_reid, 'o-', label='Curtis-Reid', color='blue')
place_point_labels(f_calls_curtis_reid, error_norm_curtis_reid, h_curtis_reid, 'blue', shift_x=0.12, shift_y=0.55, fs=6.5)

plt.plot(f_calls_gill_murray[-1:], error_norm_gill_murray[-1:], 'o-', label='Gill-Murray', color='purple')
place_point_labels(f_calls_gill_murray[-1:], error_norm_gill_murray[-1:], 
                   h_gill_murray[-1:], color='purple', shift_x=0, shift_y=0.3)

plt.plot(f_calls_autodx, error_norm_autodx, 'o-', label='AutoDX', color='green')
place_point_labels(f_calls_autodx, error_norm_autodx, h_auto_dx, 'green', shift_x=0, shift_y=0.5)

plt.plot(f_calls_projection_method, error_norm_projection_method, 'o-', label='Proj. Method', color='red')
place_point_labels(f_calls_projection_method, error_norm_projection_method,
                   h_projection_method, 'red', shift_x=0.2, shift_y=0)

plt.yscale("log")
plt.xlabel("Function calls", fontsize=13)
plt.ylabel(r"Normalized Truncation Error, $TE_{x_{1}}^{y}$ [%]", fontsize=13)
plt.xlim([0, int(f_calls_autodx[-1] + 2)])
plt.xticks(range(1,int(f_calls_autodx[-1] + 2)))
plt.ylim([10**(-10), 10**(-2)])
plt.legend()
plt.tight_layout()
plt.savefig('error_plot_parks_function_all_methods.png')
plt.close()


