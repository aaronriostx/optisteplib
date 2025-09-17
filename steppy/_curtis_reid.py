#! /usr/bin/env python

import sys

import numpy as np
import pandas as pd

from ._finite_differences import *
from ._utils import call_counter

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
    
    return np.array([h0])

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
                max_function_calls=100, p_norm_order=2, h_option="mean", verbose=False):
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
    :param int max_function_calls: (Optional) Maximum number of function calls for the algorithm (Default: 100).
    :param int p_norm_order: Order of the error p-norm. Defaults to L2 norm (Default: 2)
    :param string h_option: Used for multiple evaluation points. Can use the "min, "max", or "mean" option to determine initial step size (Default: "mean")
    :param boolean verbose: (Optional) Prints algorithm progression to console (Default: False)

    :returns: h_opt, first_order_FD_central_derivative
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

    # Wrap function with call counter
    f = call_counter(f)
    
    # Get upper and lower limits from the tolerance range
    lower_tol = target_ratio/10
    upper_tol = target_ratio*100
    
    while (iters < max_iters):
        
        # Compute the finite differences
        forward_fd = jacobian(f, x, h_i, method="forward")
        central_fd = jacobian(f, x, h_i, method="central")

        # Compute the truncation error norm
        epsilon_t = np.linalg.norm(truncation_error_estimate(forward_fd, central_fd), ord=p_norm_order)

        # Compute the roundoff error norm
        epsilon_r = np.linalg.norm(rounding_error_estimate(f, x, machine_epsilon, h_i), ord=p_norm_order)

        # Update the current global error ratio
        current_error_ratio = error_ratio(epsilon_t, epsilon_r)

        # Print the algorithm progression
        if verbose:
            print(f'Iteration: {iters:^3} | Number of function calls: {f.calls:^3} | Global error ratio: {current_error_ratio:^3,.3e} | Step size: {h_i} ')
        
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

        # Check if number of function calls are passed limit
        if (f.calls >= max_function_calls):

            if verbose == True:
                print(f'Maximum number of function calls surpassed. Exiting with last tested step size: {h_i}')
            
            # Exit algorithm
            break

    return h_i, central_fd
    