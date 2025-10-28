#! /usr/bin/env python

import sys

import numpy as np
import pandas as pd

from ._finite_differences import *
from ._utils import call_counter

np.seterr(divide='ignore', invalid='ignore')

def initial_hs(f, x, error_bound, *args, **kwargs):
    """Computes the initial step size for the 2nd order FD derivative (phi).

    This function takes in the user-defined single variable function,
    evaluation point (x) and error bound and returns an initial step size.
    Methodology adapted from Gill.

    :param callable f: The user-defined single variable function (i.e f(x))
    :param float x: The evaluation point for the 2nd order FD derivative operation
    :param float error_bound: User-defined error bound, typically prescribed as the machine precision.


    :returns: Initial step size value for the 2nd order FD derivative (phi)
    """

    # Evaluate function at evaluation point
    y = f(x, *args, **kwargs)


    # Compute hs using double precision evaluation
    hs = 2*(1 + np.abs(x))*np.sqrt(error_bound/(1+np.abs(np.mean(y))))
    hs = np.atleast_2d(hs)

    # Compute mean along rows
    hs_mean = np.mean(hs, axis=0)

    return hs_mean

def conditional_error(error_bound, hs, phi, p_norm_order):
    """Computes the conditional error from user-defined error bound, current step size and
    2nd-order central difference derivative approximation (phi).

    :param float error_bound: User-defined error bound, typically prescribed as the machine precision.
    :param float hs: The step size for the CFD operation to approximate the 2nd-order derivative
    :param float phi: The 2nd-order central difference approximation (phi)
    :param int p_norm_order: Order of the error p-norm. Defaults to L2 norm (Default: 2)

    :returns: Float value for the conditional error to be optimized.
    """
    # Compute the denominator
    denominator = (hs**2*np.abs(phi))

    # Compute conditional error array and replace np.inf with 0
    conditional_error = (4*error_bound)/denominator
    conditional_error[conditional_error == np.inf] = 0

    # Make sure there is at least 1 dimension
    if conditional_error.ndim == 2:   # shape (3,3)
        conditional_error = conditional_error[None, :, :]

    # Get only the main components from the hessian
    nvars = hs.size
    nresponses = conditional_error.shape[0]

    conditional_error_main_derivs = np.zeros((nvars, nresponses))
    for i in range(nvars):
        conditional_error_main_derivs[i] = conditional_error[:, i, i]

    # Compute the error p-norm
    error_norm = np.linalg.norm(conditional_error_main_derivs, ord=p_norm_order, axis=1)

    return error_norm

def optimal_step_size(error_bound, phi):
    """Computes the optimal step size for the forward finite difference (FFD) approximation
    of the first derivative.

    :param float error_bound: User-defined error bound, typically prescribed as the machine precision.
    :param float phi: The 2nd-order central difference approximation (phi)

    :returns: Float value for the optimized step size for the FFD approximation
    """

    # Make sure there is at least 1 dimension
    if phi.ndim == 2:
        phi = phi[None, :, :]

    # Extract only main derivative values
    nvars = phi.shape[0]
    nresponses = phi.shape[1]

    phi_main_only = np.zeros((nresponses, nvars))

    for i in range(nresponses):
        phi_main_only[i] = phi[:, i, i]

    # Compute optimal step size from partial 2nd-order derivative vector, phi
    h_opt = 2*np.sqrt(error_bound/np.abs(phi_main_only))

    # Replace infs with 0s
    h_opt[h_opt == np.inf] = 0

    # Take the max of each array
    h_opt = np.max(h_opt, axis=1)

    return h_opt

def gill_murray(f, x, lower_c_bound=0.001, upper_c_bound=0.10, 
                error_bound=sys.float_info.epsilon, max_iters=100, main_only=True, 
                max_function_calls=100, p_norm_order=2, verbose=False, *args, **kwargs):
    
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
    :param bool main_only: (Optional) Option to compute mixed derivatives in hessian function. (Default: False)
    :param int max_function_calls: (Optional) Maximum number of function calls for the algorithm (Default: 100).
    :param int p_norm_order: Order of the error p-norm. Defaults to L2 norm (Default: 2)
    :param boolean verbose: (Optional) Prints algorithm progression to console (Default: False)

    :returns: h_opt, first_order_FD_forward_derivative
    """
    # Compute the number of perturbed variables
    nvars = x.size

    # Initialize state variables
    iters = 0

    # Wrap function with call counter
    f = call_counter(f)

    # Compute nominal function evaluation before looping
    f0 = f(x, *args, **kwargs)

    # Compute initial step size
    hs = initial_hs(f, x, error_bound, *args, **kwargs)

    # Compute initial phi
    phi = hessian(f, x, hs, f0, method="central", main_only=main_only, *args, **kwargs)

    # Compute initial conditional error
    cond_error_current = conditional_error(error_bound, hs, phi, p_norm_order)

    # Setup optimization loop
    while (iters < max_iters) and (f.calls < max_function_calls):

        # Check if all conditional errors are within bounds
        if np.all(cond_error_current <= upper_c_bound) and np.all(cond_error_current >= lower_c_bound):

            # Compute the optimal step size and exit
            h_i = optimal_step_size(error_bound, phi)
            break
    
        # Check each component of the conditional error array
        for idx, cond_error in enumerate(cond_error_current):

            # Update the step size if cond error is below lower bound
            if (cond_error < lower_c_bound):
                hs[idx] = hs[idx]/10
            
            # Update the step size if cond error is above upper bound
            elif (cond_error > upper_c_bound):
                hs[idx] = hs[idx]*10
        
        # Compute phi with updated step sizes
        phi = hessian(f, x, hs, f0, method="central", *args, **kwargs)

        # Compute conditional error
        cond_error_current = conditional_error(error_bound, hs, phi, p_norm_order)

        # Compute optimal step size based off current evaluations
        h_i = optimal_step_size(error_bound, phi)

        # Print information to console
        if verbose == True:
            print(f'Iteration: {iters:^3} | Number of function calls: {f.calls:^3} | Cond. error norm: {cond_error_current} | Step size: {h_i} ')

        # Update number of iterations
        iters += 1

        # Safety check: If cond. error is inf and h is inf, resort to the rule-of-thumb estimate
        if np.all(cond_error_current == np.inf) and np.all(h_i == np.inf):
            print('Condition error is infinite due to Phi=0. Resorting to rule-of-thumb estimate')
            h_i = np.sqrt(error_bound)*np.ones(nvars)
            break
    
    # Compute the derivative with optimal step size
    deriv_opt = jacobian(f, x, h_i, f0, method="forward", *args, **kwargs)

    # Check which conditions were met after loop
    if not (f.calls < max_function_calls) and (verbose == True):
        print(f"Maximum number of function calls surpassed. Exiting with last tested step size: {h_i}")
    elif not (iters < max_iters) and (verbose == True):
        print(f"Maximum number of iterations surpassed. Exiting with last tested step size: {h_i}")
    elif (verbose == True):
        print("Optimal step sizes found for all perturbed variables successfully.")

    # Return optimal step size
    return h_i, deriv_opt
