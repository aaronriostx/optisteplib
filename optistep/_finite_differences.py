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

def jacobian(func, x, h, f0, method="central",  perturbation_flags=None, *args, **kwargs):
    """
    Compute Jacobian of f: R^m -> R^n using finite differences.

    Parameters
    ----------
    func : callable
        Function f(x) returning a vector (R^n).
    x : ndarray, shape (m,)
        Input vector.
    h : ndarray, shape (m,)
        Step sizes for each input variable.
    f0 : ndarray
        Nominal function evaluation vector (R^n).
    method : str
        "forward", "backward", or "central"
    perturbation_flags : ndarray, shape (m, )
        1 or 0 as entries to indicate which parameter is perturbed. Non-perturbed variables return 0 in the Jacobian

    Returns
    -------
    J : ndarray, shape (m, n)
        Jacobian matrix.
    """
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    f0 = np.asarray(f0, dtype=float)

    m = x.size
    n = f0.size
    J = np.zeros((m, n))

    # If perturbation_flags exists, only perturb the variables indicated and leave the rest of the rows to be equal to 0.
    if perturbation_flags is not None:
        perturbed_indices = np.where(perturbation_flags == 1)[0].tolist()
        for i in perturbed_indices:
            if method == "forward":
                x_step = x.copy()
                x_step[i] += h[i]
                J[i, :] = (func(x_step, *args, **kwargs) - f0) / h[i]

            elif method == "backward":
                x_step = x.copy()
                x_step[i] -= h[i]
                J[i, :] = (f0 - func(x_step, *args, **kwargs)) / h[i]

            elif method == "central":
                x_forward = x.copy()
                x_backward = x.copy()
                x_forward[i] += h[i]
                x_backward[i] -= h[i]
                J[i, :] = (func(x_forward, *args, **kwargs) - func(x_backward, *args, **kwargs)) / (2*h[i])

            else:
                raise ValueError("method must be 'forward', 'backward', or 'central'")

    # By default, loop through all perturbed variables (m)
    else:
        for i in range(m):
            if method == "forward":
                x_step = x.copy()
                x_step[i] += h[i]
                J[i, :] = (func(x_step, *args, **kwargs) - f0) / h[i]

            elif method == "backward":
                x_step = x.copy()
                x_step[i] -= h[i]
                J[i, :] = (f0 - func(x_step, *args, **kwargs)) / h[i]

            elif method == "central":
                x_forward = x.copy()
                x_backward = x.copy()
                x_forward[i] += h[i]
                x_backward[i] -= h[i]
                J[i, :] = (func(x_forward, *args, **kwargs) - func(x_backward, *args, **kwargs)) / (2*h[i])

            else:
                raise ValueError("method must be 'forward', 'backward', or 'central'")

    return J

def hessian(f, x, h, f0, method="central", perturbation_flags=None, main_only=False, *args, **kwargs):
    """
    Compute Hessian(s) of a function f: R^m -> R^n.
    
    Parameters
    ----------
    f : callable
        Function f(x) that returns scalar or vector (shape (n,)).
    x : ndarray, shape (m,)
        Input vector.
    h : ndarray, shape (m,)
        Step sizes for each input.
    f0 : ndarray
        Nominal function evaluation vector (R^n).
    method : str
        "forward", "backward", or "central".
    perturbation_flags : ndarray, shape (m, )
        1 or 0 as entries to indicate which parameter is perturbed. Non-perturbed variables return 0 in the Jacobian
    main_only : bool
        Option to compute mixed derivatives, "True" or "False"
    
    Returns
    -------
    H : ndarray
        If f returns scalar: shape (m, m).
        If f returns vector: shape (n, m, m).
    """
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    f0 = np.atleast_1d(f0)
    n = f0.size
    m = len(x)

    # Allocate Hessian(s)
    if n == 1:
        H = np.zeros((m, m))
    else:
        H = np.zeros((n, m, m))

    # Check if perturbation_flags is passed
    if perturbation_flags is not None:
        perturbed_indices = np.where(perturbation_flags == 1)[0].tolist()
        for i in perturbed_indices:

            # Diagonal second derivatives
            if method == "forward":
                x1 = x.copy(); x1[i] += h[i]
                x2 = x.copy(); x2[i] += 2*h[i]
                diff = (np.atleast_1d(f(x2, *args, **kwargs)) - 2*np.atleast_1d(f(x1, *args, **kwargs)) + f0) / (h[i]**2)
            elif method == "backward":
                x1 = x.copy(); x1[i] -= h[i]
                x2 = x.copy(); x2[i] -= 2*h[i]
                diff = (f0 - 2*np.atleast_1d(f(x1, *args, **kwargs)) + np.atleast_1d(f(x2, *args, **kwargs))) / (h[i]**2)
            elif method == "central":
                x1 = x.copy(); x1[i] += h[i]
                x2 = x.copy(); x2[i] -= h[i]
                diff = (np.atleast_1d(f(x1, *args, **kwargs)) - 2*f0 + np.atleast_1d(f(x2, *args, **kwargs))) / (h[i]**2)
            else:
                raise ValueError("method must be 'forward', 'backward', or 'central'")
            
            if n == 1:
                H[i, i] = diff
            else:
                H[:, i, i] = diff

            # Mixed partials (symmetric)
            for j in range(i+1, m):
                if method == "central":
                    x_pp = x.copy(); x_pp[i] += h[i]; x_pp[j] += h[j]
                    x_pm = x.copy(); x_pm[i] += h[i]; x_pm[j] -= h[j]
                    x_mp = x.copy(); x_mp[i] -= h[i]; x_mp[j] += h[j]
                    x_mm = x.copy(); x_mm[i] -= h[i]; x_mm[j] -= h[j]
                    if main_only==True:
                        diff = 0
                    else:
                        diff = (np.atleast_1d(f(x_pp, *args, **kwargs)) - np.atleast_1d(f(x_pm, *args, **kwargs))
                                - np.atleast_1d(f(x_mp, *args, **kwargs)) + np.atleast_1d(f(x_mm, *args, **kwargs))) / (4*h[i]*h[j])
                elif method == "forward":
                    x_pp = x.copy(); x_pp[i] += h[i]; x_pp[j] += h[j]
                    x_pi = x.copy(); x_pi[i] += h[i]
                    x_pj = x.copy(); x_pj[j] += h[j]
                    if main_only==True:
                        diff = np.zeros(len(f0))
                    else:
                        diff = (np.atleast_1d(f(x_pp, *args, **kwargs)) - np.atleast_1d(f(x_pi, *args, **kwargs))
                                - np.atleast_1d(f(x_pj, *args, **kwargs)) + f0) / (h[i]*h[j])
                elif method == "backward":
                    x_mm = x.copy(); x_mm[i] -= h[i]; x_mm[j] -= h[j]
                    x_mi = x.copy(); x_mi[i] -= h[i]
                    x_mj = x.copy(); x_mj[j] -= h[j]
                    if main_only==True:
                        diff = np.zeros(len(f0))
                    else:
                        diff = (np.atleast_1d(f(x_mm, *args, **kwargs)) - np.atleast_1d(f(x_mi, *args, **kwargs))
                                - np.atleast_1d(f(x_mj, *args, **kwargs)) + f0) / (h[i]*h[j])

                if n == 1:
                    H[i, j] = H[j, i] = diff
                else:
                    H[:, i, j] = H[:, j, i] = diff

    # By default, loop through all perturbed variables (m)
    else:
        for i in range(m):
            
            # Diagonal second derivatives
            if method == "forward":
                x1 = x.copy(); x1[i] += h[i]
                x2 = x.copy(); x2[i] += 2*h[i]
                diff = (np.atleast_1d(f(x2, *args, **kwargs)) - 2*np.atleast_1d(f(x1, *args, **kwargs)) + f0) / (h[i]**2)
            elif method == "backward":
                x1 = x.copy(); x1[i] -= h[i]
                x2 = x.copy(); x2[i] -= 2*h[i]
                diff = (f0 - 2*np.atleast_1d(f(x1, *args, **kwargs)) + np.atleast_1d(f(x2, *args, **kwargs))) / (h[i]**2)
            elif method == "central":
                x1 = x.copy(); x1[i] += h[i]
                x2 = x.copy(); x2[i] -= h[i]
                diff = (np.atleast_1d(f(x1, *args, **kwargs)) - 2*f0 + np.atleast_1d(f(x2, *args, **kwargs))) / (h[i]**2)
            else:
                raise ValueError("method must be 'forward', 'backward', or 'central'")
            
            if n == 1:
                H[i, i] = diff
            else:
                H[:, i, i] = diff

            # Mixed partials (symmetric)
            for j in range(i+1, m):
                if method == "central":
                    x_pp = x.copy(); x_pp[i] += h[i]; x_pp[j] += h[j]
                    x_pm = x.copy(); x_pm[i] += h[i]; x_pm[j] -= h[j]
                    x_mp = x.copy(); x_mp[i] -= h[i]; x_mp[j] += h[j]
                    x_mm = x.copy(); x_mm[i] -= h[i]; x_mm[j] -= h[j]
                    if main_only==True:
                        diff = 0
                    else:
                        diff = (np.atleast_1d(f(x_pp, *args, **kwargs)) - np.atleast_1d(f(x_pm, *args, **kwargs))
                                - np.atleast_1d(f(x_mp, *args, **kwargs)) + np.atleast_1d(f(x_mm, *args, **kwargs))) / (4*h[i]*h[j])
                elif method == "forward":
                    x_pp = x.copy(); x_pp[i] += h[i]; x_pp[j] += h[j]
                    x_pi = x.copy(); x_pi[i] += h[i]
                    x_pj = x.copy(); x_pj[j] += h[j]
                    if main_only==True:
                        diff = np.zeros(len(f0))
                    else:
                        diff = (np.atleast_1d(f(x_pp, *args, **kwargs)) - np.atleast_1d(f(x_pi, *args, **kwargs))
                                - np.atleast_1d(f(x_pj, *args, **kwargs)) + f0) / (h[i]*h[j])
                elif method == "backward":
                    x_mm = x.copy(); x_mm[i] -= h[i]; x_mm[j] -= h[j]
                    x_mi = x.copy(); x_mi[i] -= h[i]
                    x_mj = x.copy(); x_mj[j] -= h[j]
                    if main_only==True:
                        diff = np.zeros(len(f0))
                    else:
                        diff = (np.atleast_1d(f(x_mm, *args, **kwargs)) - np.atleast_1d(f(x_mi, *args, **kwargs))
                                - np.atleast_1d(f(x_mj, *args, **kwargs)) + f0) / (h[i]*h[j])

                if n == 1:
                    H[i, j] = H[j, i] = diff
                else:
                    H[:, i, j] = H[:, j, i] = diff
    
    return H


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
