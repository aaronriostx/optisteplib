import numpy as np
import optistep as opti

# Lets start out with a 1 variable problem with max iters 1.
def func(X):
    return np.sin(X[0])

max_iters = 0
X = np.array([np.pi/2])

# Compute nominal analysis
func = opti.call_counter(func)
func.reset_calls()
f0 = func(X)

# Forward
h = 1e-8*np.ones(len(X))
opti.jacobian(func, X, h, f0=f0, method="forward")
print(func.calls)

# Central
func.reset_calls()
opti.jacobian(func, X, h, method="central")
print(func.calls)

opti.curtis_reid(func, X, f0=f0, verbose=True, max_iters=max_iters)
opti.gill_murray(func, X, f0=f0, verbose=True, max_iters=max_iters)
opti.auto_dx(func, X, verbose=True, max_iters=max_iters)
opti.projection_method(func, X, f0=f0, verbose=True, max_iters=max_iters)
opti.auto_dx(func, X, f0=f0, verbose=True, max_iters=max_iters, method="forward")
opti.projection_method(func, X, f0=f0, verbose=True, max_iters=max_iters, method="forward")