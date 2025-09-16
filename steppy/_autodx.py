#! /usr/bin/env python

from functools import wraps

import pandas as pd
import numpy as np

from ._finite_differences import *
from ._utils import call_counter

def initial_step_size_ADX(x, eps, h_option):
    """
    Calculates the initial step size based on the input value and a small epsilon.

    :param float or array-like x: Input value(s) for which the initial step size is calculated (float or array-like).
    :param float eps: A small positive constant used to scale the step size.

    :returns float or array-like h0: The initial step size calculated as a power of 2.
    """

    h = eps*(1.0 + np.abs(x))
    p = np.log(h)/np.log(2)
    h0 = 2.0**(np.round(p))

    # Get a single step size based off of h_option
    if h_option == "min":
        h0 = np.min(h0)
    elif h_option == "max":
        h0 = np.max(h0)
    elif h_option == "mean":
        h0 = np.mean(h0)
    else:
        raise Exception("Please choose a valid h_option ('min', 'max', 'mean')") 
    
    return np.array([h0])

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

def correct_optimal_step_size(h, t, d):
    t_star = (1+(1/t)**d)/(1-t**n)
    correction_factor = (t_star)**(-1/(n+d))
    h_opt = correction_factor*h
    return h_opt

def auto_dx(f, x, scheme='central', eps=1e-3, t=0.5, argvals=(), kwargs={},
         TE_tol=0.01, max_iters=100, max_function_calls=100, desired_TE_error=None,
         p_norm_order=np.inf, h_option="mean", verbose=False, h_limit=2**(-52), h_opt_correction=False):
    """
    Implements an iterative AutoDX-like algorithm to compute the optimize step size,
    and corresponding truncation error estimate for a given function 'f'.

    :param callable f: The function to differentiate.
    :param float or array-like,  x: Input value(s) at which the derivative is evaluated.
    :param string scheme: (Optional) Finite difference sampling scheme (Default: 'central')
    :param float, eps: (Optional) Small positive constant used to compute the initial step size (Default: 1e-3).
    :param float t: (Optional) Step size reduction ratio. Typically an inverse power of 2 (Default: 0.5).
    :param tuple argvals: Arguments for function f (Default: ()).
    :param dict kwargs: Keyword arguments for function f (Default: {}).
    :param float TE_tol: (Optional) Tolerance for truncation error slope (Default: 0.01).
    :param int max_iters: (Optional) Maximum number of iterations for the algorithm (Default: 100).
    :param int max_function_calls: (Optional) Maximum number of function calls for the algorithm (Default: 100).
    :param float or None desired_TE_error: (Optional) Desired truncation error threshold (Default: None).
    :param int p_norm_order: Order of the error p-norm. Defaults to L2 norm (Default: 2)
    :param string h_option: Used for multiple evaluation points. Can use the "min, "max", or "mean" option to determine initial step size (Default: "mean")
    :param bool verbose: (Optional) Prints algorithm progression to console (Default: False).
    :param float h_limit: (Optional) Limit to prevent step sizes smaller than a specified precision. (Default: 2**(-52))
    :param bool h_opt_correction: (Optional) Apply correction to optimal step size (Default: False)

    :returns: h_opt, FD_derivative
    """

    # Initialize  variables
    iters = 0
    valid_truncation_flag = False
    nvars = len(x)
    d = 1 # Order of derivative

    # Wrap function with call counter
    f = call_counter(f)

    # Initialize truncation error
    TE_prev = 0

    # Initialize finite difference scheme
    if scheme=='central':
        diff_func = central_fd_diff
    elif scheme=='forward':
        diff_func = forward_fd_diff

    if verbose == True:
        print('Valid truncation flag: OFF')

    # Compute the initial step size
    h0 = initial_step_size_ADX(x, eps, h_option)

    if verbose == True:
        print(f'Initial step size: {h0}')

    # Compute the order of accuracy depending on user-defined parameters. Do it only once
    if scheme=='central':
        n = 2
    elif scheme=='forward':
        n = 1

    # Loop based on number of iterations
    while (iters <= max_iters):

        # Compute the next step size
        h1 = t*h0

        # Check if the step sizes are not smaller than machine precision
        if (h0 <= h_limit) or (h1 <= h_limit):
            # Print error statement and exit algorithm
            print(f'Step sizes (h0,h1) are smaller than {h_limit}. Algorithm terminated.')
            break

        # Compute finite difference derivatives and update function calls
        FD1 = diff_func(f, x, h0)
        FD2 = diff_func(f, x, h1)

        # Compute the truncation error and condition error estimate. (TE=Cn*h**n)
        TE, Cn = t_error_estimate(FD1, FD2, h0, t, n)

        # Compute the norm of the truncation error
        TE_norm = np.linalg.norm(TE, ord=p_norm_order)

        # Compute the truncation error slope mean
        slope_TE = np.mean(t_error_slope(TE, TE_prev, h0, h1))

        if verbose == True:
            print(f'Iteration: {iters:^3} | Number of function calls: {f.calls:^3} | Truncation error norm: {TE_norm} | Truncation error slope: {slope_TE}  | Step size: {h1} ')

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
            if h_opt_correction == True:
                h_opt = correct_optimal_step_size(h1, t, d)
            else:
                h_opt = h1

            if verbose == True:
                print(f'Optimal step size: {h_opt}')

            # Exit algorithm
            break

        # If the desired truncation error is reached, then exit out
        elif (valid_truncation_flag == True) and (desired_TE_error != None) and (TE <= desired_TE_error):

            # The current step size is optimal. A correction factor is applied
            if h_opt_correction == True:
                h_opt = correct_optimal_step_size(h1, t, d)
            else:
                h_opt = h1

            if verbose == True:
                print(f'Optimal step size: {h_opt}')

            # Exit algorithm
            break
        
        # Check if number of function calls are passed limit
        elif (f.calls >= max_function_calls):

            # The current step size is optimal. A correction factor is applied
            if h_opt_correction == True:
                h_opt = correct_optimal_step_size(h1, t, d)
            else:
                h_opt = h1
            
            if verbose == True:
                print(f'Maximum number of function calls surpassed. Exiting with last tested step size: {h_opt}')
            
            # Exit algorithm
            break
            
        else:
            # Update the step size and go back to beginnning
            h0 = h1

        # Update iters and TE error variables
        iters += 1
        TE_prev = TE

    return h_opt, FD2