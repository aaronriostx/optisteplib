import optistep as opti
import numpy as np

def func(x):
    return np.array([np.sin(x[0]**2)*np.exp(x[0]), x[0]**4, x[1]**5])

x = np.array([1, 2])

h_opt, deriv = opti.projection_method(func, x, verbose=True)

print('h_opt:')
print(h_opt)
print('deriv')
print(deriv)