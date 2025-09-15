import numpy as np
import steppy as sp

# Define evaluation point(s)
X = np.array([[1, 2, 3, 4, 5]])

def simple_func(X):
    return np.sin(X)+np.exp(X**2)

# Test Curtis-Reid algorithm. Make sure optimal step size is obtained and not 0
def test_curtis_reid():
    h_opt = sp.curtis_reid(simple_func, X, verbose=True, h_option="mean")
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0

# Test Gill-Murray algorithm. Make sure optimal step size is obtained and not 0
def test_gill_murray():
    h_opt = sp.gill_murray(simple_func, X, verbose=True, h_option="mean")
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0

# Test AutoDX algorithm. Make sure optimal step size is obtained and not 0
def test_auto_dx():
    h_opt = sp.auto_dx(simple_func, X, verbose=True, h_option="mean")
    print(f'Optimal step size: {h_opt}')
    assert h_opt != 0
