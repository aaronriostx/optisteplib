#! /usr/bin/env python

import sys

import numpy as np
import pandas as pd

from ._finite_differences import *
from ._utils import call_counter

def initial_hs(f, x, error_bound, h_option):
    """Computes the initial step size for the 2nd order FD derivative (phi).

    This function takes in the user-defined single variable function,
    evaluation point (x) and error bound and returns an initial step size.
    Methodology adapted from Gill.

    :param callable f: The user-defined single variable function (i.e f(x))
    :param float x: The evaluation point for the 2nd order FD derivative operation
    :param float error_bound: User-defined error bound, typically prescribed as the machine precision.
    :param string h_option: Used for multiple evaluation points. Can use the "min, "max", or "mean" option to determine initial step size (Default: "mean")


    :returns: Initial step size value for the 2nd order FD derivative (phi)
    """

    # Evaluate function at evaluation point
    y = f(x)

    # Compute hs using double precision evaluation
    hs = 2*(1 + np.abs(x))*np.sqrt(error_bound/(1+np.abs(y)))

    # Get a single step size based off of h_option
    if h_option == "min":
        hs = np.min(hs)
    elif h_option == "max":
        hs = np.max(hs)
    elif h_option == "mean":
        hs = np.mean(hs)
    else:
        raise Exception("Please choose a valid h_option ('min', 'max', 'mean')") 

    return np.array([hs])

def conditional_error(error_bound, hs, phi, p_norm_order):
    """Computes the conditional error from user-defined error bound, current step size and
    2nd-order central difference derivative approximation (phi).

    :param float error_bound: User-defined error bound, typically prescribed as the machine precision.
    :param float hs: The step size for the CFD operation to approximate the 2nd-order derivative
    :param float phi: The 2nd-order central difference approximation (phi)
    :param int p_norm_order: Order of the error p-norm. Defaults to L2 norm (Default: 2)

    :returns: Float value for the conditional error to be optimized.
    """

    # Compute conditional error array
    conditional_error = (4*error_bound)/(hs**2*np.abs(phi))

    # Compute the error p-norm
    error_norm = np.linalg.norm(conditional_error.flatten(), ord=p_norm_order) # TODO: figure out why this doesn't work

    return error_norm

def optimal_step_size(error_bound, phi, h_option):
    """Computes the optimal step size for the forward finite difference (FFD) approximation
    of the first derivative.

    :param float error_bound: User-defined error bound, typically prescribed as the machine precision.
    :param float phi: The 2nd-order central difference approximation (phi)
    :param string h_option: Used for multiple evaluation points. Can use the "min, "max", or "mean" option to determine initial step size (Default: "mean")

    :returns: Float value for the optimized step size for the FFD approximation
    """

    # Compute optimal step size from partial 2nd-order derivative vector, phi
    h_opt = 2*np.sqrt(error_bound/np.abs(phi))

    # Get a single step size based off of h_option
    if h_option == "min":
        h_opt = np.min(h_opt)
    elif h_option == "max":
        h_opt = np.max(h_opt)
    elif h_option == "mean":
        h_opt = np.mean(h_opt)
    else:
        raise Exception("Please choose a valid h_option ('min', 'max', 'mean')") 
    return np.array([h_opt])

def gill_murray(f, x, lower_c_bound=0.001, upper_c_bound=0.10, 
                error_bound=sys.float_info.epsilon, max_iters=100,
                max_function_calls=100, p_norm_order=2, h_option="mean", verbose=False):
    
    """Runs the Gill-Murray algorithm to determine optimal step size for first derivative of a function

    User-defined function is used and evaluated at the evaluation point. The algorithm
    uses passed in conditional error bounds and error bound parameters to minimize the total error
    on the finite difference calculation.

    :param callable f: The function to differentiate.
    :param float x: Evaluation point passed into the function
    :param float lower_c_bound: (Optional) Lower bound to threshold the conditional error (Default: 0.001)
    :param float upper_c_bound: (Optional) Upper bound to threshold the conditional error (Default: 0.10)
    :param float error_bound: Error bound (Default: 2**(-53))
    :param int max_iters: Maximum iterations of the optimization loop (Default: 100)
    :param int max_function_calls: (Optional) Maximum number of function calls for the algorithm (Default: 100).
    :param int p_norm_order: Order of the error p-norm. Defaults to L2 norm (Default: 2)
    :param string h_option: Used for multiple evaluation points. Can use the "min, "max", or "mean" option to determine initial step size (Default: "mean")
    :param boolean verbose: (Optional) Prints algorithm progression to console (Default: False)

    :returns: h_opt, first_order_FD_forward_derivative
    """

    # Initialize state variables
    iters = 0

    # Wrap function with call counter
    f = call_counter(f)

    # Compute initial step size
    hs_initial = initial_hs(f, x, error_bound, h_option)

    # Compute initial phi
    phi = hessian(f, x, hs_initial, method="central")

    # Compute initial conditional error
    cond_error_current = conditional_error(error_bound, hs_initial, phi, p_norm_order)

    # Compute initial step size based off initial parameters
    h_optimal_initial = optimal_step_size(error_bound, phi, h_option)

    # Setup optimization loop
    while cond_error_current < lower_c_bound or cond_error_current > upper_c_bound:

        # Update hs and phi if conditional error is out of bounds
        if cond_error_current > upper_c_bound:
            hs = hs_initial*10
            phi = hessian(f, x, hs, method="central")

        elif cond_error_current < lower_c_bound:
            hs = hs_initial/10
            phi = hessian(f, x, hs, method="central")

        # Compute conditional error with updated values
        cond_error_current = conditional_error(error_bound, hs, phi, p_norm_order)

        # Compute optimal step size based off current evaluations
        h_i = optimal_step_size(error_bound, phi, h_option)

        # Print information to console
        if verbose == True:
            print(f'Iteration: {iters:^3} | Number of function calls: {f.calls:^3} | Cond. error norm: {cond_error_current} | Step size: {h_i} ')

        # Update number of iterations
        iters += 1

        # Check if number of iterations are passed
        if iters >= max_iters:
            break

        # Check if number of function calls are passed limit
        elif (f.calls >= max_function_calls):

            if verbose == True:
                print(f'Maximum number of function calls surpassed. Exiting with last tested step size: {h_i}')
            
            # Exit algorithm
            break

        # Safety check: If cond. error is inf and h is inf, resort to the rule-of-thumb estimate
        elif (cond_error_current == np.inf) and (h_i == np.inf):
            print('Condition error is infinite due to Phi=0. Resorting to rule-of-thumb estimate')
            h_i = np.array([np.sqrt(error_bound)])
            break
    
    # Compute the derivative with optimal step size
    deriv_opt = jacobian(f, x, h_i, method="forward")

    # Return optimal step size
    return h_i, deriv_opt
