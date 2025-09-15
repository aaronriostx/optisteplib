import numpy as np

# Generic first-order finite differences for f'(x)
def forward_fd_diff(func, x, h):
    """First-order forward finite difference derivative.

    This function takes in a single-variable function at a given evaluation point (x) and step size (h)

    :param callable func: The user-defined single variable function (i.e f(x))
    :param array x: Array contain scalar input parameters
    :param array h: The applied step size

    :returns: Partial derivative array using forward finite difference method
    """
    # Make sure entries are float
    x = x.astype(float)
    h = h.astype(float)

    # Compute the number of input parameters passed and number of evaluation points
    n = x.shape[0]
    m = x.shape[1]

    # Initialize empty array to store derivatives
    dfdx = np.zeros((n, m))

    # Compute nominal evaluation
    f_nominal = func(x)

    for i in range(n):

        # Apply perturbations
        dx = x.copy()
        dx[i] += h[i]

        # Compute partial derivative and assign to array
        dfdx[i] = (func(dx) - f_nominal) / h[i]

    return dfdx

def backward_fd_diff(func, x, h):
    """First-order backward finite difference derivative.

    This function takes in a single-variable function at a given evaluation point (x) and step size (h)

    :param callable func: The user-defined single variable function (i.e f(x))
    :param array x: Array contain scalar input parameters
    :param array h: The applied step size

    :returns: Partial derivative array using backward finite difference method
    """
    # Make sure entries are float
    x = x.astype(float)
    h = h.astype(float)

    # Compute the number of input parameters passed and number of evaluation points
    n = x.shape[0]
    m = x.shape[1]

    # Initialize empty array to store derivatives
    dfdx = np.zeros((n, m))

    # Compute nominal evaluation
    f_nominal = func(x)

    for i in range(n):

        # Apply perturbations
        dx = x.copy()
        dx[i] -= h[i]

        # Compute partial derivative and assign to array
        dfdx[i] = (f_nominal - func(dx)) / h[i]

    return dfdx

def central_fd_diff(func, x, h):
    """First-order central finite difference derivative.

    This function takes in a single-variable function at a given evaluation point (x) and step size (h)

    :param callable func: The user-defined single variable function (i.e f(x))
    :param array x: Array contain scalar input parameters
    :param array h: The applied step size

    :returns: Partial derivative array using central finite difference method
    """
    # Make sure entries are float
    x = x.astype(float)
    h = h.astype(float)

    # Compute the number of input parameters passed and number of evaluation points
    n = x.shape[0]
    m = x.shape[1]

    # Initialize empty array to store derivatives
    dfdx = np.zeros((n, m))

    for i in range(n):

        # Apply perturbations
        dx_forward = x.copy()
        dx_backward = x.copy()
        dx_forward[i] += h[i]
        dx_backward[i] -= h[i]

        # Compute partial derivative and assign to array
        dfdx[i] = (func(dx_forward) - func(dx_backward)) / (2*h[i])
        
    return dfdx

# 2nd-order central difference derivative for Gill Murray
def central_difference_2nd_order(func, x, hs):
    """Performs the central finite difference (CFD) operation on a single-variable function
    to approximate the 2nd-order derivative.

    This function takes in a single-variable function at a given evaluation point (x) and step size (hs)

    :param callable func: The user-defined single variable function (i.e f(x))
    :param array x: The evaluation point for the FFD operation
    :param array hs: The step size for the CFD operation to approximate the 2nd-order derivative

    :returns: Float value for CFD 2nd-order derivative (phi) at evaluation point, x
    """
    # Make sure entries are float
    x = x.astype(float)
    hs = hs.astype(float)

    # Compute the number of input parameters passed and number of evaluation points
    n = x.shape[0]
    m = x.shape[1]

    # Initialize empty array to store derivatives
    phi = np.zeros((n, m))

    # Compute nominal evaluation
    f_nominal = func(x)

    for i in range(n):

        # Apply perturbations
        dx_forward = x.copy()
        dx_backward = x.copy()
        dx_forward[i] += hs[i]
        dx_backward[i] -= hs[i]

        # Compute partial derivative and assign to array
        phi[i] = (func(dx_forward) - 2*f_nominal + func(dx_backward)) / (hs[i]**2)

    return phi

# Fornberg finite difference weights
def weights_fornberg(z, x, m):
    """
    Calculates finite difference (FD) weights using Fornberg's method.

    Parameters
    ----------
    z : float
        Location where approximations are to be accurate.
    x : array_like
        1D array of grid points (distinct, but otherwise arbitrarily located).
    m : int
        Highest derivative order to compute weights for.

    Returns
    -------
    c : ndarray
        Array of shape (m+1, len(x)) containing FD weights.
        Row j contains weights for the j-th derivative (j=0,...,m).
    """
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)

    c = np.zeros((m+2, n))
    c[1, 0] = 1.0

    x1 = np.tile(x, (n, 1))
    A = x1.T - x1

    t = np.ones(n)
    b = np.cumprod(np.column_stack([t, A]), axis=1)

    rm = np.cumsum(np.ones((m+2, n-1)), axis=0) - 1

    # --- fixed version of d update ---
    d = np.diag(b).copy()
    d[:n-1] = d[:n-1] / d[1:n]

    for i in range(1, n):  # MATLAB is 1-based
        mn = min(i+1, m+1)

        c[1:mn+1, i] = d[i-1] * (
            rm[:mn, 0] * c[:mn, i-1] - (x[i-1] - z) * c[1:mn+1, i-1]
        )

        num = ( (x[i] - z) * c[1:mn+1, :i] - rm[:mn, :i] * c[:mn, :i] )
        den = (x[i] - x1[:mn, :i])
        c[1:mn+1, :i] = num / den

    return c[1:, :]