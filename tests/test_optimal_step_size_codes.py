import numpy as np
import optistep as opti

# Define evaluation point and a simple scalar function
X = np.array([1])

def simple_func(X):
    return np.sin(X[0]**2)*np.exp(X[0])

# Test Curtis-Reid algorithm. Make sure optimal step size is obtained and not 0
def test_curtis_reid():
    h_opt = opti.curtis_reid(simple_func, X, verbose=True)
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0

# Test Gill-Murray algorithm. Make sure optimal step size is obtained and not 0
def test_gill_murray():
    h_opt = opti.gill_murray(simple_func, X, verbose=True)
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0

# Test AutoDX algorithm. Make sure optimal step size is obtained and not 0
def test_auto_dx_forward():
    h_opt = opti.auto_dx(simple_func, X, verbose=True, method='forward')
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0

# Test AutoDX algorithm. Make sure optimal step size is obtained and not 0
def test_auto_dx_central():
    h_opt = opti.auto_dx(simple_func, X, verbose=True, method='central')
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0

# Test AutoDX algorithm. Desired truncation error
def test_auto_dx_desired_error():
    desired_TE_error = 1e-4
    h_opt = opti.auto_dx(simple_func, X, verbose=True, method='central', desired_TE_error=desired_TE_error)
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0

# Test AutoDX algorithm. Desired max function calls
def test_auto_dx_desired_error2():
    desired_TE_error = 1e-4
    h_opt = opti.auto_dx(simple_func, X, verbose=True, method='central', max_function_calls=20)
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0

# Test projection method algorithm
def test_projection_method():
    h_opt = opti.projection_method(simple_func, X, verbose=True)
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0