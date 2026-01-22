import numpy as np
import optistep as opti

# Lets start out with a 1 variable problem with max iters 1.
def func(X):
    return np.sin(X[0]*X[1]*X[2]*X[3])

max_iters = 0
X = np.array([np.pi/2, 1, 1, 1])

# Compute nominal analysis
func = opti.call_counter(func)

f0 = func(X)

# Forward
func.reset_calls()
h = 1e-8*np.ones(len(X))
opti.jacobian(func, X, h, f0=f0, method="forward")
print(func.calls)

# Central
func.reset_calls()
opti.jacobian(func, X, h, method="central")
print(func.calls)

# Tests
def test_curtis_reid_calls():
    func.reset_calls()
    nvars = X.size
    # With max_iters=0, one complete iteration is performed:
    # - f0: 1 call
    # - forward jacobian: nvars calls
    # - central jacobian: 2*nvars calls
    # - final central jacobian for updated derivatives: 2*nvars calls
    num_calls_check = 1 + nvars + 2*nvars + 2*nvars
    opti.curtis_reid(func, X, verbose=True, max_iters=0)
    assert func.calls == num_calls_check
opti.curtis_reid(func, X, verbose=True, max_iters=max_iters)
opti.gill_murray(func, X, f0=f0, verbose=True, max_iters=max_iters)
opti.auto_dx(func, X, f0=f0, verbose=True, max_iters=max_iters)
opti.projection_method(func, X, f0=f0, verbose=True, max_iters=max_iters)
opti.auto_dx(func, X, f0=f0, verbose=True, max_iters=max_iters, method="forward")
opti.projection_method(func, X, f0=f0, verbose=True, max_iters=max_iters, method="forward")
