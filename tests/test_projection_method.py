import optistep as opti
import numpy as np

def func(x):
    return np.array([np.sin(x[0]**2)*np.exp(x[0]), x[0]**4, x[1]**5])

x = np.array([1, 2])

h_opt, deriv = opti.projection_method(func, x, verbose=True)

print(f'h_opt: {h_opt}')
print(f'deriv: {deriv}')