import numpy as np
import optistep as opti

# Define evaluation points
X = np.array([1, 0.5, np.pi/2])

def ishigami(X, a=7, b=0.05):
    X1, X2, X3 = X
    Y = np.sin(X1) + a*(np.sin(X2))**2 + b*X3**4*np.sin(X1)
    return Y

verbose_option = True

ishigami = opti.call_counter(ishigami)

# nominal_evaluation = ishigami(X)
nominal_evaluation = None

# Method-specific max function calls
# Curtis-Reid and Gill-Murray have lower minimum requirements (10)
# AutoDX and Projection Method require higher minimum (14)
max_f_calls_CR_GM = 12
max_f_calls_ADX_PROJ = 16

# Test Curtis-Reid algorithm. Make sure optimal step size is obtained and not 0
def test_curtis_reid():
    ishigami.reset_calls()
    h_opt, deriv = opti.curtis_reid(ishigami, X, verbose=verbose_option, max_function_calls=max_f_calls_CR_GM, f0=nominal_evaluation)
    print(f'Function calls: {ishigami.calls}')
    assert (ishigami.calls <= max_f_calls_CR_GM) and (np.all(h_opt != 0)) and (np.all(deriv != 0))

# Test Gill-Murray algorithm. Make sure optimal step size is obtained and not 0
def test_gill_murray():
    ishigami.reset_calls()
    h_opt, deriv = opti.gill_murray(ishigami, X, verbose=verbose_option, max_function_calls=max_f_calls_CR_GM, f0=nominal_evaluation)
    print(f'Function calls: {ishigami.calls}')
    assert (ishigami.calls <= max_f_calls_CR_GM) and (np.all(h_opt != 0)) and (np.all(deriv != 0))


# Test AutoDX algorithm. Make sure optimal step size is obtained and not 0
def test_auto_dx():
    ishigami.reset_calls()
    h_opt, deriv = opti.auto_dx(ishigami, X, verbose=verbose_option, max_function_calls=max_f_calls_ADX_PROJ, f0=nominal_evaluation)
    print(f'Function calls: {ishigami.calls}')
    assert (ishigami.calls <= max_f_calls_ADX_PROJ) and (np.all(h_opt != 0)) and (np.all(deriv != 0))

def test_proj_method():
    ishigami.reset_calls()
    h_opt, deriv = opti.projection_method(ishigami, X, verbose=verbose_option, max_function_calls=max_f_calls_ADX_PROJ, f0=nominal_evaluation)
    print(f'Function calls: {ishigami.calls}')
    assert (ishigami.calls <= max_f_calls_ADX_PROJ) and (np.all(h_opt != 0)) and (np.all(deriv != 0))
