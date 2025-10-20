import optistep as opti
import numpy as np

def func(x):
    return x[0]**4

x = np.array([2])

opti.projection_method(func, x)