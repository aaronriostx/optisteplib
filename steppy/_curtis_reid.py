#! /usr/bin/env python

import sys

import numpy as np
import pandas as pd

from ._finite_differences import *

def initial_step_size_CR(x, machine_epsilon, h_option):

    # Compute initial step size
    h0 = x*(machine_epsilon**(1/3))

    # Get a single step size based off of h_option
    if h_option == "min":
        h0 = np.min(h0)
    elif h_option == "max":
        h0 = np.max(h0)
    elif h_option == "mean":
        h0 = np.mean(h0)
    else:
        raise Exception("Please choose a valid h_option ('min', 'max', 'mean')") 
    
    return h0

def truncation_error_estimate(forward_fd, central_fd):
    return np.abs(central_fd - forward_fd)

def rounding_error_estimate(func, x, machine_epsilon, h):
    return 0.5*np.abs(func(x))*machine_epsilon/h

def error_ratio(epsilon_t, epsilon_r):
    return np.abs(epsilon_t/epsilon_r)

def update_step_size(h_i, u_i, u_target):

    # Return the max argument
    max_term = np.max([u_i, 1])
    return h_i*np.sqrt(u_target/max_term)

def curtis_reid(f, x, h_range=None, target_ratio=100, 
                machine_epsilon=np.finfo(float).eps, max_iters=100, 
                p_norm_order=np.inf, h_option="mean", verbose=False):
    """Runs the Curtis-Reid algorithm to determine optimal step size for first derivative of a function

    User-defined function is used and evaluated at the evaluation point. The algorithm
    uses passed in conditional error bounds and error bound parameters to minimize the total error
    on the central finite difference calculation.

    :param callable f: The function to differentiate.
    :param float x: Evaluation point passed into the function
    :param float h0: (Optional) User-defined initial step size (Default: x*(machine_epsilon**(1/3)))
    :param array h_range: (Optional) Range for acceptable tested step sizes (Default: h0*np.array([1e-3, 1e3]))
    :param float target_ratio: (Optional) Target ratio between truncation and roundoff error estimates (Default: 100)
    :param float machine_epsilon: (Optional) Floating-point decimal precision (Default: 2**(-53))
    :param int max_iters: (Optional) Number of maximum iterations to find optimal step size (Default: 100)
    :param int p_norm_order: Order of the error p-norm. Defaults to L-infinity norm (Default: np.inf)
    :param string h_option: Used for multiple evaluation points. Can use the "min, "max", or "mean" option to determine initial step size (Default: "mean")
    :param boolean verbose: (Optional) Prints algorithm progression to console (Default: False)

    :returns: h_opt, first_order_FD_central_derivative

    Examples
    --------

    Import the required libraries

    >>> import numpy as np
    >>> import steppy as sp

    Define the function and the evaluation point to differentiate

    >>> def Fike_func(X):
    ...     return np.exp(X[0])/np.sqrt(np.sin(X[0])**3 + np.cos(X[0])**3)

    >>> X = np.array([1])

    Call the Curtis-Reid algorithm (Optional: use the verbose method to see algorithm progression)

    >>> sp.curtis_reid(Fike_func, X, verbose=True)
    Iteration:  0  | Number of function calls:  5  | Truncation error: 3.065e-06 | Roundoff error: 5.741e-11 | Error ratio: 5.339e+04 | Step size: [6.05545445e-06] 
    Iteration:  1  | Number of function calls: 10  | Truncation error: 1.305e-07 | Roundoff error: 1.327e-09 | Error ratio: 9.836e+01 | Step size: [2.62073759e-07]
    (array([2.62073759e-07]), array([2.27789881]))

    """
    
    # Compute a single initial step size
    h0 = initial_step_size_CR(x, machine_epsilon, h_option)
    if h_range == None:
        h_range = h0*np.array([1e-3, 1e3])

    # Initialize current error ratio and step size
    current_error_ratio = 0
    h_i = h0
    h_min = h_range[0]
    h_max = h_range[1]
    iters = 0
    num_of_calls = 0
    
    # Get upper and lower limits from the tolerance range
    lower_tol = target_ratio/10
    upper_tol = target_ratio*100
    
    while (iters < max_iters):
        
        # Compute the finite differences
        forward_fd = forward_fd_diff(f, x, h_i)
        central_fd = central_fd_diff(f, x, h_i)
        num_of_calls += 4

        # Compute the truncation error
        epsilon_t = truncation_error_estimate(forward_fd, central_fd)

        # Compute the roundoff error
        epsilon_r = rounding_error_estimate(f, x, machine_epsilon, h_i)
        num_of_calls += 1

        # Update current ratio
        current_error_ratio = np.linalg.norm(error_ratio(epsilon_t, epsilon_r), ord=p_norm_order)

        # Print the algorithm progression
        if verbose:
            print(f'Iteration: {iters:^3} | Number of function calls: {num_of_calls:^3} | Error ratio norm: {current_error_ratio:^3,.3e} | Step size: {h_i} ')
        
        # Condition
        if (lower_tol < current_error_ratio < upper_tol):
            break
        else:
            # Update the step size
            h_i_plus_1 = update_step_size(h_i, current_error_ratio, target_ratio)

            if h_i_plus_1 == h_i:
                break
            else:
                if h_i_plus_1 >= h_max:
                    h_i_plus_1 = h_max
                    break
                elif h_i_plus_1 <= h_min:
                    h_i_plus_1 = h_min
                    break
                else:
                    pass
                    
            # Update before looping        
            h_i = h_i_plus_1
        
        # Update the iters
        iters = 1 + iters

    return h_i, central_fd
    