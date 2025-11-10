import numpy as np
import optistep as opti

# Define evaluation point(s)
X = np.array([1])

def simple_func(X):
    y1 = np.sin(X[0])+np.exp(X[0]**2)
    y2 = np.cos(X[0])
    y3 = np.cos(X[0]**2)
    return np.array([y1, y2, y3])

# Nominal analysis
f0 = simple_func(X)

# Test Curtis-Reid algorithm. Make sure optimal step size is obtained and not 0
def test_curtis_reid():
    h_opt = opti.curtis_reid(simple_func, X, f0=f0, verbose=True)
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0

# Test Gill-Murray algorithm. Make sure optimal step size is obtained and not 0
def test_gill_murray():
    h_opt = opti.gill_murray(simple_func, X, f0=f0, verbose=True)
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0

# Test AutoDX algorithm. Make sure optimal step size is obtained and not 0
def test_auto_dx():
    h_opt = opti.auto_dx(simple_func, X, verbose=True)
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0

# Test Projection method algorithm. Make sure optimal step size is obtained and not 0
def test_auto_dx():
    h_opt = opti.auto_dx(simple_func, X, verbose=True)
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0

