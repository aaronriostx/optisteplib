#! /usr/bin/env python

from functools import wraps

import pandas as pd
import numpy as np

import pyoti.sparse as oti
import gfdpy as gfd

def initial_step_size(x, eps):
    """
    Calculates the initial step size based on the input value and a small epsilon.

    :param float or array-like x: Input value(s) for which the initial step size is calculated (float or array-like).
    :param float eps: A small positive constant used to scale the step size.

    :returns float or array-like h0: The initial step size calculated as a power of 2.
    """

    h = eps*(1.0 + np.abs(x))
    p = np.log(h)/np.log(2)
    h0 = 2.0**(np.round(p))
    return h0

def t_error_estimate(FD1, FD2, h_i, t, n):
    """
    Estimates the truncation error and scaling factor for a first-order partial derivative based on the user-defined step size ratio.

    :param float FD1: First finite difference value.
    :param float FD2: Second finite difference value (corresponding to a different step size).
    :param float h_i: Step size used for the first finite difference value.
    :param float t: Step size reduction ratio (Select an inverse power of 2).
    :param int n: Order of accuracy of the finite difference method.

    :returns tuple (TE_estimate, Cn): (TE_estimate (float), Estimated truncation error; Cn (float), Scaling factor for the truncation error).
    """

    # Truncation error estimate based of partial derivative estimates at different step sizes and user-defined step size reduction ratio
    TE_estimate = np.abs(((FD2-FD1)/(1 - t**n)))
    Cn = TE_estimate/(h_i**(n))
    return TE_estimate, Cn

def t_error_slope(TE_1, TE_2, h1, h2):
    """
    Computes the slope of the truncation error on a log-log scale.

    :param float TE_1: First truncation error estimate value at a step size h1.
    :param float TE_2: Second truncation error estimate value at a step size h2 (h2 < h1).
    :param float h1: First step size.
    :param float h2: Second step size (usually determined from the applied step size ratio (h2=(t)*h1)). Please confirm.

    :returns float slope_TE: Slope of the truncation error on a log-log scale.
    """

    # Compute the slope on log-log scale (i.e ln(y2-y1)/ln(x2-x1))
    slope_TE = np.abs(np.log(TE_2/TE_1)/np.log(h2/h1))
    return slope_TE

def order_of_accuracy(order, d, distribution):
    """
    Function that returns the order of accuracy (n) from the (Generalized Finite Difference) gfd method

    :param int order: The truncation order for the gfd method.
    :param int d: The order of the derivative
    :param string distribution: Sampling scheme used for the gfd.evaluate_derivatives method.

    :returns int n: The order of accuracy for the finite difference derivative of order (d) and gfd truncation order (order).
    """

    # Check distribution
    if (distribution == 'forward') or (distribution == 'backward'):
        n = int(order - d + 1)
    elif (distribution == 'both'):
        if (order - d) % 2 == 0:
            n = int(order - d + 2)
        else:
            n = int(order - d + 1)
    elif (distribution == 'mixed'):
        raise ValueError('distribution not supported, please choose another sampling distribution')

    return n

def call_counter(func):
    """
    Decorator to count the number of function calls.

    :param callable func: The user-defined function.

    :returns wrapper: The wrapper that contains the current number of function evaluations.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        wrapper.calls += 1
        return func(*args, **kwargs)
    wrapper.calls = 0

    # Add a method to reset the counter
    def reset():
        wrapper.calls = 0

    wrapper.reset_calls = reset
    return wrapper

def main(f, X, eps, t, dirArray, order, distribution, argvals=(), kwargs={},
         TE_tol=0.01, max_iters=100, desired_TE_error=None, verbose=False,
         export_intermediate_data=False, h_limit=2**(-52)):
    """
    Implements an iterative AutoDX-like algorithm to compute the optimize step size,
    and corresponding truncation error estimate for a given function 'f'.

    :param callable f: The function to differentiate.
    :param float or array-like,  X: Input value(s) at which the derivative is evaluated.
    :param float, eps: Small positive constant used to compute the initial step size.
    :param float t: Step size reduction ratio (Select an inverse power of 2).
    :param array-like dirArray: The OTI direction to extract the derivative using the gfd method.
    :param int order: The truncation order for the gfd method.
    :param string distribution: Sampling scheme used for the gfd.evaluate_derivatives method.
    :param tuple argvals: Arguments for function f (Default: ()).
    :param dict kwargs: Keyword arguments for function f (Default: {}).
    :param float TE_tol: (Optional) Tolerance for truncation error slope (Default: 0.01).
    :param int max_iters: (Optional) Maximum number of iterations for the algorithm (Default: 100).
    :param float or None desired_TE_error: (Optional) Desired truncation error threshold (Default: None).
    :param bool verbose: (Optional) Prints detailed debugging information (Default: False).
    :param bool export_intermediate_data: (Optional) Exports .npz file with step size, truncation and condition error, etc. for each iteration (Default: False).
    :param float h_limit: (Optional) Limit to prevent step sizes smaller than a specified precision. (Default: 2**(-52))
    :returns None: The function prints results to the console or exits the loop when conditions are met.

    Examples
    --------

    Import the AutoDX module and the other dependencies

    >>> import sso_package.python.auto_dx as auto_dx
    >>> import gfdpy as gfd 
    >>> import pyoti.sparse as oti
    >>> oti.set_printoptions(terms_print=-1) # Print all im. coeffs.

    Define callable function to differentiate. It is required that the function is formatted to pass and return an array-like evaluation point and output, respectively.
    Here, we are defining a univariate function (Fike's function).

    >>> def Fike_func(X):
    ...     return np.exp(X[0])/np.sqrt(np.sin(X[0])**3 + np.cos(X[0])**3)

    Now, we setup user-defined parameters. We are using the ``both`` sampling distribution to compute and find the optimal step size for the first-order central difference derivative.
    Since we want the first derivative, we set the dirArray argument to ``[1]``. Additionally, we want to evaluate the derivative at ``x=1``.

    >>> distribution = 'both'
    >>> dirArray = [1]
    >>> X = [1]

    AutoDX intentionally uses large step sizes in order to successively reduce step size until we start to induce roundoff error. 
    For this example, we set a variable ``eps`` to be 2x of the evaluation point. ``eps`` should be a power of 2.

    >>> eps = 2**(1)

    Lastly, we define the step size reduction ratio, ``t``. This determines how much the next step size is reduced to search for the optimal step size.
    It should be an inverse power of 2.

    >>> t = 2**(-1)

    Now, we can run the AutoDX program with the option ``export_intermediate_data = True``. It exports the variables that are updated for each iteration of the AutoDX program.
    The ``verbose`` option allows to print out the progress of the AutoDX algorithm to the console.

    >>> data = auto_dx.main(f, x, eps, t, dirArray, order, distribution, 
    ...               export_intermediate_data=True, verbose=True) 

    Now, we post-process the results to extract the optimal step size.

    >>> h_opt = data['h_opt_corr']
    >>> print(h_opt)
    optimal step size: 4.806217383937352e-06

    """

    # Initialize  variables
    iters = 1
    valid_truncation_flag = False
    function_evals_count = 0
    nvars = len(X)
    function_evals_count = 0

    if verbose == True:
        print('Valid truncation flag: OFF')

    # Compute the initial step size
    h0 = initial_step_size(X, eps)

    if verbose == True:
        print(f'Initial step size: {h0}')

    # Initialize dictionary and arrays
    if export_intermediate_data == True:

        # Create empty dictionary
        data_dict = {}

        # Initialize arrays
        h0_array = []
        h1_array = []
        TE_array = []
        Cn_array = []
        slope_TE_array = []

    # Initialize truncation error
    TE_prev = 0

    # Compute the order of accuracy depending on user-defined parameters. Do it only once
    d = int(np.sum(dirArray))
    n = order_of_accuracy(order, d, distribution)

    if verbose == True:
        print(f'Order of accuracy of derivative of interest: {n}')
        print(f'Initial function calls: {function_evals_count}')

    # Loop based on number of iterations
    while (iters <= max_iters):

        # Compute the next step size
        h1 = t*h0

        # Check if the step sizes are not smaller than machine precision
        if (h0 <= h_limit) or (h1 <= h_limit):
            # Print error statement and exit algorithm
            print(f'Step sizes (h0,h1) are smaller than {h_limit}. Algorithm terminated.')
            break

        if verbose == True:
            print(f'h0, h1: ({h0}, {h1})')

        if export_intermediate_data == True:

            # Append to arrays
            h0_array.append(h0)
            h1_array.append(h1)

        # Count number of evaluations passed into function
        perts = gfd.generate_sample_perts( 
            nvars, order, 
            distribution=distribution, 
            stepSize=h0
        )
        function_evals_count += perts.shape[1]
        if verbose == True:
            print(f'Number of function calls: {function_evals_count:^3}')

        # Evaluate at the first step size
        Y_gfd_1 = gfd.evaluate_derivatives(
            f,   # Pass the function.
            X,      # Pass the evaluation point.
            order,  # Pass the order of derivative requested.
            distribution = distribution, # Use forward sampling for this analysis.
            stepSize = h0, # Step size defined for the analysis.
            argvals = argvals, # Arguments for f
            kwargs = kwargs # Keyword arguments for f
        )
        # Extract derivative of interest
        FD1 = Y_gfd_1[0].get_deriv(dirArray)

        # Count number of evaluations passed into function
        perts = gfd.generate_sample_perts( 
            nvars, order, 
            distribution=distribution, 
            stepSize=h1
        )
        function_evals_count += perts.shape[1]
        if verbose == True:
            print(f'Number of function calls: {function_evals_count:^3}')
            
        # Evaluate at the second step size
        Y_gfd_2 = gfd.evaluate_derivatives(
            f,   # Pass the function.
            X,      # Pass the evaluation point.
            order,  # Pass the order of derivative requested.
            distribution = distribution, # Use forward sampling for this analysis.
            stepSize = h1, # Step size defined for the analysis.
            argvals = argvals, # Arguments for f
            kwargs = kwargs # Keyword arguments for f
        )
        # Extract derivative of interest
        FD2 = Y_gfd_2[0].get_deriv(dirArray)

        # Compute the truncation error and condition error estimate. (TE=Cn*h**n)
        TE, Cn = t_error_estimate(FD1, FD2, h0, t, n)

        if verbose == True:
            print(f'TE_estimate: {TE}')

        # Append to arrays
        if export_intermediate_data == True:

            # Append to array
            TE_array.append(TE)
            Cn_array.append(Cn)

        # Compute the truncation error slope
        slope_TE = t_error_slope(TE, TE_prev, h0, h1)

        if verbose == True:
            print(f'truncation error slope: {slope_TE}')

        # Append to arrays
        if export_intermediate_data == True:

            # Append to array
            slope_TE_array.append(slope_TE)

        # Check how close the truncation error slope is to n
        if (np.abs(slope_TE-n) <= TE_tol) and (np.isnan(slope_TE) == False) and (valid_truncation_flag == False):

            # The truncation error is still good. Now we compute Cn From Eq. 2.33
            _, Cn_stored = t_error_estimate(FD1, FD2, h0, t, n)

            # Update the consecutive step sizes
            h0 = h1

            # Set the flag to true
            valid_truncation_flag = True

            if verbose == True:
                print('Valid truncation flag: ON')

        # If the truncation slope starts to deviate, compute the optimal step size and exit algorithm
        elif (valid_truncation_flag == True) and (np.abs(slope_TE-n) > TE_tol):

            # The current step size is optimal. A correction factor is applied
            t_star = (1+(1/t)**d)/(1-t**n)
            correction_factor = (t_star)**(-1/(n+d))
            h_opt = correction_factor*h1

            if verbose == True:
                print(f'optimal step size: {h_opt}')

            # Exit algorithm
            break

        # If the desired truncation error is reached, then exit out
        elif (valid_truncation_flag == True) and (desired_TE_error != None) and (TE <= desired_TE_error):

            # The current step size is optimal. A correction factor is applied
            t_star = (1+(1/t)**d)/(1-t**n)
            correction_factor = (t_star)**(-1/(n+d))
            h_opt = correction_factor*h1

            if verbose == True:
                print(f'optimal step size: {h_opt}')

            # Exit algorithm
            break

        else:
            # Update the step size and go back to beginnning
            h0 = h1

        # Update iters and TE error variables
        iters += 1
        TE_prev = TE

    # Print iterations
    if verbose == True:
        print(f'Total iterations: {iters}')

    # Return intermediate values
    if export_intermediate_data == True:

        # Assign arrays to dictionary
        data_dict["h0"] = h0_array
        data_dict["h1"] = h1_array
        data_dict["TE"] = TE_array
        data_dict["Cn"] = Cn_array
        data_dict["h_opt_uncorr"] = h1
        data_dict["h_opt_corr"] = h_opt
        return h_opt, TE, data_dict

    return h_opt, TE