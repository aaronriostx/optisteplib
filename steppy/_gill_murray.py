#! /usr/bin/env python

import sys

import numpy as np
import pandas as pd

def initial_hs(f, x, error_bound):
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
    y = f(x)

    # Compute hs using double precision evaluation
    hs = 2*(1 + np.abs(x))*np.sqrt(error_bound/(1+np.abs(y)))

    return hs

def central_difference(f, x, hs):
    """Performs the central finite difference (CFD) operation on a single-variable function
    to approximate the 2nd-order derivative.

    This function takes in a single-variable function at a given evaluation point (x) and step size (hs)

    :param callable f: The user-defined single variable function (i.e f(x))
    :param float x: The evaluation point for the FFD operation
    :param float hs: The step size for the CFD operation to approximate the 2nd-order derivative

    :returns: Float value for CFD 2nd-order derivative (phi) at evaluation point, x
    """

    # Compute Phi
    phi = (f(x+hs) - 2*f(x) + f(x-hs))/hs**2

    return phi

def conditional_error(error_bound, hs, phi):
    """Computes the conditional error from user-defined error bound, current step size and
    2nd-order central difference derivative approximation (phi).

    :param float error_bound: User-defined error bound, typically prescribed as the machine precision.
    :param float hs: The step size for the CFD operation to approximate the 2nd-order derivative
    :param float phi: The 2nd-order central difference approximation (phi)

    :returns: Float value for the conditional error to be optimized.
    """
    return (4*error_bound)/(hs**2*np.abs(phi))

def optimal_step_size(error_bound, phi):
    """Computes the optimal step size for the forward finite difference (FFD) approximation
    of the first derivative.

    :param float error_bound: User-defined error bound, typically prescribed as the machine precision.
    :param float phi: The 2nd-order central difference approximation (phi)

    :returns: Float value for the optimized step size for the FFD approximation
    """
    return 2*np.sqrt(error_bound/np.abs(phi))

def machine_precision():
    """Extracts machine precision value of the OS. Value used to optimize step size in Gill's method

    :returns: Float value for machine precision (epsilon)
    """
    epsilon = sys.float_info.epsilon
    return epsilon

def gill_murray(f, x, lower_c_bound=0.001, upper_c_bound=0.10, output_csv_filename=None, error_bound=machine_precision(), max_iters=100, print_info=False):
    """Runs the algorithm to determine optimal step size for first derivative of a function

    User-defined function is used and evaluated at the evaluation point. The algorithm
    uses passed in conditional error bounds and error bound parameters to minimize the total error
    on the finite difference calculation.

    :param callable f: The function to differentiate.
    :param float x: Evaluation point passed into the function
    :param float lower_c_bound: (Optional) Lower bound to threshold the conditional error (Default: 0.001)
    :param float upper_c_bound: (Optional) Upper bound to threshold the conditional error (Default: 0.10)
    :param string output_csv_filename: (Optional) Name of output csv containing algorithm data (Default: None)
    :param float error_bound: Error bound (Default: Machine precision (i.e. 2**(-53)))
    :param int max_iters: Maximum iterations of the optimization loop (Default: 100)
    :param boolean print_info: Prints the conditional error and optimized step size (Default: False)

    :returns: Pandas dataframe containing optimal step size history

    Examples
    --------

    Import the Gill/Murray module and the other dependencies

    >>> import sso_package.python.gill_murray as gill_murray
    >>> import numpy as np

    Define callable function to differentiate. Here, we are defining a univariate function (Fike's function).

    >>> def func(x):
    ...     return np.exp(x)/np.sqrt(np.sin(x)**3 + np.cos(x)**3)

    Now, we setup user-defined parameters. We want to evaluate the derivative at ``x=1``.

    >>> x = 1

    Now, we can compute the optimal step size and extract info.

    >>> gill_murray.main(func, x, print_info=True)
    iteration: 1
    error bound: 2.220446049250313e-16
    conditional error, in range (0.001, 0.1): 0.010416666666666666
    optimized step size: 2.992926867351528e-08
    >>> 2.992926867351528e-08

    """

    # If output csv filename is provided, make sure it is a string
    if (type(output_csv_filename) != str) and (output_csv_filename != None):
        raise ValueError('Verify that csv filename is a string')
    
    # Initialize pandas dataframe and arrays to store data
    if output_csv_filename:
        df = pd.DataFrame()
        cond_error_array = []
        hs_array = []
        h_optimal_array = []

    # Initialize state variables
    iter = 0
    function_evals_count = 0

    # Compute initial step size
    function_evals_count += len(x)
    hs_initial = initial_hs(f, x, error_bound)

    # Compute initial phi
    function_evals_count += len(x) + 2 # TODO: This is hard-coded. Need to generalize.
    phi = central_difference(f, x, hs_initial)

    # Compute  initial conditional error
    cond_error_current = conditional_error(error_bound, hs_initial, phi)

    # Compute initial step size based off initial parameters
    h_optimal_initial = optimal_step_size(error_bound, phi)

    # Append initialized values to arrays
    if output_csv_filename:
        cond_error_array.append(cond_error_current)
        hs_array.append(hs_initial)
        h_optimal_array.append(h_optimal_initial)

    # Setup optimization loop
    while cond_error_current < lower_c_bound or cond_error_current > upper_c_bound:

        # Update hs and phi if conditional error is out of bounds
        if cond_error_current > upper_c_bound:
            hs = hs_initial*10
            function_evals_count += len(x) + 2 # TODO: This is hard-coded. Need to generalize.
            phi = central_difference(f, x, hs)

        elif cond_error_current < lower_c_bound:
            hs = hs_initial/10
            function_evals_count += len(x) + 2 # TODO: This is hard-coded. Need to generalize.
            phi = central_difference(f, x, hs)

        # Compute conditional error with updated values
        cond_error_current = conditional_error(error_bound, hs, phi)

        # Compute optimal step size based off current evaluations
        h_optimal_current = optimal_step_size(error_bound, phi)

        # Append initialized values to arrays
        if output_csv_filename:
            cond_error_array.append(cond_error_current)
            hs_array.append(hs)
            h_optimal_array.append(h_optimal_current)

        # Update number of iterations
        iter += 1
        if iter >= max_iters:
            break

    # Print information to console
    if print_info == True:
        print(f'iteration: {iter}')
        print(f'Number of function calls: {function_evals_count:^3}')
        print(f'error bound: {error_bound}')
        print(f'conditional error, in range ({lower_c_bound}, {upper_c_bound}): {cond_error_current}')
        print(f'optimized step size: {h_optimal_current}')

    # Write data to dataframe
    if output_csv_filename:
        
        # Assign arrays to dataframe
        df['Cond. Error'] = cond_error_array
        df['2nd-order step size'] = hs_array
        df['1st-order optimal step size'] = h_optimal_array

        # Export to file
        df.to_csv(output_csv_filename, index=True)

    # Return optimal step size
    return h_optimal_current
