import numpy as np
import matplotlib.pyplot as plt
import optistep as opti

def func(X):
    X1, X2, X3, X4, X5, X6, X7, X8, X9, X10 = X
    Y = np.array([np.sin(X1), X2**4, np.exp(X3**2), X4**2, np.cos(X5), np.sin(X6), X7**4, np.exp(X8**2), X9**2, np.cos(X10)])
    # X1, X2 = X
    # Y = np.array([np.sin(X1), X2**4])
    return Y

# def true_derivs(X):
#     X1, X2, X3, X4, X5, X6, X7, X8, X9, X10 = X
#     dYdX = 

func = opti.call_counter(func)
X = np.ones(10)
nvars = len(X)

methods = [opti.curtis_reid, opti.gill_murray, opti.auto_dx, opti.projection_method]
labels = ['Curtis-Reid', 'Gill-Murray', 'AutoDX', 'Proj. Method']
num_methods = len(methods)

# Allocate array
f_calls_array = np.zeros((num_methods, nvars))

plt.figure()
for i, method in enumerate(methods):
    # Assign perturbation flags
    p_flags = np.zeros(nvars, dtype=int)
    for j in range(1, nvars+1):

        p_flags[:j] = 1
        print(p_flags)

        # Reset calls
        func.reset_calls()

        # Call optistep module
        h_opt, deriv = method(func, X, perturbation_flags=p_flags, verbose=True, max_function_calls=1e6)

        # Append f_calls
        f_calls_array[i, j-1] = func.calls
    
    plt.plot(np.arange(nvars)+1, f_calls_array[i, :], 'o-', label=labels[i])
      
print(f_calls_array)    

plt.legend()
plt.xlabel('Number of variables')
plt.ylabel('Number of function calls')
plt.show()