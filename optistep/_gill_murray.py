#! /usr/bin/env python

import sys

import numpy as np

from ._finite_differences import *
from ._utils import call_counter, compute_minimum_function_calls, MaxCallsExceeded, check_function_call_budget, filter_by_abs_max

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
                max_function_calls=100, p_norm_order=2, optimize_max_gradient=False, verbose=False,
                perturbation_flags=None, f0=None, progress_data=False, progress_filename='gill_murray_progress_data', *args, **kwargs):
    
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
    :param bool optimize_max_gradient: (Optional) Finds absolute max gradient in array and optimizes against that particular value (Default: False)
    :param bool verbose: (Optional) Prints algorithm progression to console (Default: False)
    :param array-like perturbation_flags: (Optional) Flags to indicate which input variables to perturb. By default, all input variables are perturbed (Default: np.ones(len(x)))
    :param array-like f0: (Optional) Array containing simulation results for the nominal evaluation. (Default: None)
    :param bool progress_data: (Optional) Exports tested step sizes and corresponding derivatives to .npz file (Default: False).
    :param string progress_filename: (Optional) Prefix for .npz file exported for progress data (Default: gill_murray_progress_data).

    :returns: h_opt, first_order_FD_forward_derivative
    """
    # Compute the number of perturbed variables
    nvars = x.size

    # Check if perturbation_flags was passed
    if perturbation_flags is None:
        perturbation_flags = np.ones(nvars)
        if verbose == True:
            print('All passed variables flagged to be perturbed')
    perturbed_indices = np.where(perturbation_flags == 1)[0].tolist()

    # Check number of minimum function evals
    total_perturbed_params = np.sum(perturbation_flags)
    minimum_f_calls = 2*total_perturbed_params + 4
    # minimum_f_calls = compute_minimum_function_calls(total_perturbed_params, method="central", order=2)
    # minimum_f_calls += compute_minimum_function_calls(total_perturbed_params, method="forward")
    if max_function_calls <= minimum_f_calls:
        raise ValueError(f"Max function calls is less than the required minimum ({max_function_calls} < {minimum_f_calls})")

    # Initialize state variables
    iters = 0

    # Wrap function with call counter
    f = call_counter(f)

    # Check f0 existence. Compute nominal function evaluation before looping
    if f0 is None:
        f0 = f(x, *args, **kwargs)
    else:
        f.calls += 1
    f0 = np.atleast_1d(f0)

    # Compute initial step size
    hs = initial_hs(f, x, error_bound, *args, **kwargs)

    # Compute initial phi
    phi = hessian(f, x, hs, f0=f0, method="central", perturbation_flags=perturbation_flags, main_only=main_only, *args, **kwargs)

    # Compute initial conditional error
    cond_error_current = conditional_error(error_bound, hs, phi, p_norm_order)

    # Initialize h_opt and deriv_opt
    h_opt = np.zeros(nvars)
    mresponses = len(f0)
    deriv_opt = np.zeros((nvars, mresponses))
    TE_norm = np.zeros(nvars)

    if progress_data == True:
        f_calls_data = np.array([])
        h_data = np.empty((0, nvars))
        deriv_data = np.empty((0, deriv_opt.shape[0], deriv_opt.shape[1]))
        truncation_error_data = np.empty((0, nvars)) # Only calculated  after step size is assigned
    
    # Using try and finally to optionally export progress data
    try:
        # Setup optimization loop
        while (iters <= max_iters) and (f.calls <= max_function_calls):
            
            # Go through each condition error
            for idx, cond_error_i in enumerate(cond_error_current):

                # Check if all conditional errors are within bounds
                if (cond_error_i <= upper_c_bound) and (cond_error_i >= lower_c_bound) and (h_opt[idx] == 0):

                    # Assign the optimal step size
                    h_opt[idx]= optimal_step_size(error_bound, phi)[idx]

                    # Assign the corresponding derivative for the perturbed variable and store the value
                    single_perturbed_flags = np.zeros(nvars)
                    single_perturbed_flags[idx] = 1
                    deriv_opt[idx, :] = jacobian(f, x, h_opt, f0=f0, perturbation_flags=perturbation_flags, method="forward", *args, **kwargs)[idx, :]

                    # Compute TE with h_opt
                    if phi.ndim == 2:   # shape (3,3)
                        phi = phi[None, :, :]
                    TE_norm[idx] = (h_opt[idx]/2)*np.linalg.norm(np.abs(phi[:, idx, idx]), axis=0)

                    # Update perturbation flags to stop perturbing variable that already has an optimal step size assigned
                    perturbation_flags[idx] = 0

                # Otherwise, scale hs and iterate
                else:

                    # Update the step size if cond error is below lower bound
                    if (cond_error_i < lower_c_bound):
                        hs[idx] = hs[idx]/10
                    
                    # Update the step size if cond error is above upper bound
                    elif (cond_error_i > upper_c_bound):
                        hs[idx] = hs[idx]*10
                    
                    # If hs is way too large, resort to rule-of-thumb
                    if hs[idx] > x[idx]:
                        if verbose == True:
                            print('Phi is close to 0. Resorting to rule-of-thumb estimate')
                        h_opt[idx] = np.sqrt(error_bound)
                        deriv_opt[idx, :] = jacobian(f, x, h_opt, f0=f0, perturbation_flags=perturbation_flags, method="forward", *args, **kwargs)[idx, :]
                        perturbation_flags[idx] = 0

            # Print information to console
            if verbose == True:
                print(f'Iteration: {iters:^3} | Number of function calls: {f.calls:^3} | Cond. error norm: {cond_error_current} | Truncation error norm {TE_norm} | Assigned step size: {h_opt} ')

            if progress_data == True:
                f_calls_data = np.append(f_calls_data, f.calls)
                h_data = np.vstack((h_data, h_opt))
                deriv_data = np.append(deriv_data, [deriv_opt], axis=0)
                truncation_error_data = np.vstack((truncation_error_data, TE_norm))
                    

            # Exit if all perturbed variables have an assigned optimal step size
            if np.all(h_opt[perturbed_indices] != 0):
                if verbose == True:
                    print(f'All optimal step sizes found for each variable in {f.calls:^3} function calls.')
                return h_opt, deriv_opt

            # Check if we have budget for the hessian call
            # Hessian with central differences needs 2*nvars calls for diagonal (main_only=True)
            # or more if main_only=False
            if main_only:
                calls_needed = 2 * int(np.sum(perturbation_flags))
            else:
                # For full hessian with mixed partials: 4*n*(n-1)/2 + 2*n where n is perturbed params
                n = int(np.sum(perturbation_flags))
                calls_needed = 2*n*(n+1)
            if not check_function_call_budget(f.calls, calls_needed, max_function_calls, verbose):
                # Compute h_opt and deriv_opt from last computed phi before returning
                zero_h_values_indices = np.where(h_opt == 0)[0].tolist()
                if zero_h_values_indices:
                    h_opt[zero_h_values_indices] = optimal_step_size(error_bound, phi)[zero_h_values_indices]

                zero_deriv_indices = np.all(deriv_opt == 0, axis=1)
                if np.any(zero_deriv_indices):
                    # Check if we have budget for at least the forward jacobian call
                    remaining_budget = max_function_calls - f.calls
                    num_zero_derivs = np.sum(zero_deriv_indices)
                    if remaining_budget >= num_zero_derivs:
                        # Create perturbation flags for only the zero derivative indices
                        temp_flags = np.zeros(nvars)
                        temp_flags[zero_deriv_indices] = 1
                        deriv_opt[zero_deriv_indices] = jacobian(f, x, h_opt, f0=f0, perturbation_flags=temp_flags, method="forward", *args, **kwargs)[zero_deriv_indices]

                if verbose:
                    print(f"Exiting with last computed derivatives at {f.calls} function calls.")
                return h_opt, deriv_opt

            # Compute phi with updated step sizes
            phi = hessian(f, x, hs, f0=f0, method="central", perturbation_flags=perturbation_flags, main_only=main_only, *args, **kwargs)

            # Update conditional errors
            filtered_indices = np.where(perturbation_flags == 1)
            cond_error_current[filtered_indices] = conditional_error(error_bound, hs, phi, p_norm_order)[filtered_indices]
            
            # Update number of iterations
            iters += 1

        # Check which conditions were met after loop
        if not (f.calls <= max_function_calls) and (verbose == True):
            print(f"Maximum number of function calls surpassed. Exiting with last tested step size: {h_opt}")
        elif not (iters <= max_iters) and (verbose == True):
            print(f"Maximum number of iterations surpassed. Exiting with last tested step size: {h_opt}")
        elif (verbose == True):
            print("Optimal step sizes found for all perturbed variables successfully.")

        # Out of the while loop means that some of the perturbed variables do not have an optimal step size
        # Replace 0 entries in h_opt accordingly
        zero_h_values_indices = np.where(h_opt == 0)[0].tolist()
        h_opt[zero_h_values_indices] = optimal_step_size(error_bound, phi)[zero_h_values_indices]

        zero_deriv_indices = np.all(deriv_opt == 0, axis=1)
        deriv_opt[zero_deriv_indices] = jacobian(f, x, h_opt, f0=f0, perturbation_flags=perturbation_flags, method="forward", *args, **kwargs)[zero_deriv_indices]

        # Return optimal step size
        return h_opt, deriv_opt
    
    # Using try and finally to optionally export progress data
    finally:
        if progress_data == True:
            np.savez(progress_filename, f_calls=f_calls_data, h=h_data, deriv=deriv_data,
                     TE=truncation_error_data)
