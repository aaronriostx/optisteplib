#! /usr/bin/env python

import sys

from ._finite_differences import *
from ._utils import call_counter, compute_minimum_function_calls, MaxCallsExceeded, check_function_call_budget, filter_by_abs_max

np.seterr(divide='ignore', invalid='ignore')

def initial_step_size_CR(x, machine_epsilon, small_eps=1e-5):

    # Compute initial step size
    h0 = (x + small_eps)*(machine_epsilon**(1/3))
    
    return h0

def truncation_error_estimate(forward_fd, central_fd):
    return np.abs(central_fd - forward_fd)

def rounding_error_estimate(func, x, machine_epsilon, h, f0=None, *args, **kwargs):
    if f0 is None:
        return 0.5*np.abs(func(x, *args, **kwargs))*machine_epsilon/(h[:, None])
    else:
        return 0.5*np.abs(f0)*machine_epsilon/(h[:, None])

def error_ratio(epsilon_t, epsilon_r):
    return np.abs(epsilon_t/epsilon_r)

def update_step_size(h_i, u_i, u_target):

    # Return the max argument
    max_term = np.max([u_i, 1])
    return h_i*np.sqrt(u_target/max_term)

def curtis_reid(f, x, h_range=None, target_ratio=100, 
                machine_epsilon=np.finfo(float).eps, max_iters=100,
                max_function_calls=100, p_norm_order=2, optimize_max_gradient=False, verbose=False, 
                small_eps=1e-5, perturbation_flags=None, f0=None, 
                progress_data=False, progress_filename='curtis_reid_progress_data', *args, **kwargs):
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
    :param bool optimize_max_gradient: (Optional) Finds absolute max gradient in array and optimizes against that particular value (Default: False)
    :param bool verbose: (Optional) Prints algorithm progression to console (Default: False)
    :param float small_eps: (Optional) Small positive constant to accomodate input parameters that are 0. (Default: 10**(-5))
    :param array-like perturbation_flags: (Optional) Flags to indicate which input variables to perturb. By default, all input variables are perturbed (Default: np.ones(len(x)))
    :param array-like f0: (Optional) Array containing simulation results for the nominal evaluation. (Default: None)
    :param bool progress_data: (Optional) Exports tested step sizes and corresponding derivatives to .npz file (Default: False).
    :param string progress_filename: (Optional) Prefix for .npz file exported for progress data (Default: curtis_reid_progress_data).

    :returns: h_opt, first_order_FD_central_derivative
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
    minimum_f_calls = 3*total_perturbed_params + 1
    # minimum_f_calls = compute_minimum_function_calls(total_perturbed_params, method="forward")
    # minimum_f_calls += compute_minimum_function_calls(total_perturbed_params, method="central")
    if max_function_calls <= minimum_f_calls:
        raise ValueError(f"Max function calls is less than the required minimum ({max_function_calls} < {minimum_f_calls})")
    
    # Compute a single initial step size
    h0 = initial_step_size_CR(x, machine_epsilon, small_eps=small_eps)
    if h_range == None:
        h_range = np.array([1e-3*h0, 1e3*h0])

    # Initialize current error ratio and step size
    h_i = h0
    h_i = np.atleast_1d(h_i)
    h_min = h_range[0]
    h_max = h_range[1]
    h_opt = np.zeros(h_i.size)
    iters = 0

    # Wrap function with call counter
    f = call_counter(f)
    
    # Get upper and lower limits from the tolerance range
    lower_tol = target_ratio/10
    upper_tol = target_ratio*100

    # Check f0 existence. Compute nominal function evaluation before looping
    if f0 is None:
        f0 = f(x, *args, **kwargs)
    else:
        f.calls += 1
    f0 = np.atleast_1d(f0)

    # Initialize optimal derivatives to store already found optimal step sizes
    mresponses = len(f0)
    deriv_opt = np.zeros((nvars, mresponses))
    central_fd = None  # Store last computed central finite differences

    if progress_data == True:
        f_calls_data = np.array([])
        h_data = np.empty((0, nvars))
        deriv_data = np.empty((0, deriv_opt.shape[0], deriv_opt.shape[1]))
        truncation_error_data = np.empty((0, nvars))
        roundoff_error_data = np.empty((0, nvars))
        total_error_data = np.empty((0, nvars))
        truncation_error_all_data = np.empty((0, deriv_opt.shape[0], deriv_opt.shape[1]))
        roundoff_error_all_data = np.empty((0, deriv_opt.shape[0], deriv_opt.shape[1]))

    # Using try and finally to optionally export progress data
    try:
        # Start optimization loop
        while (iters <= max_iters) and (f.calls <= max_function_calls):

            # Check if we have budget for the jacobian calls needed in this iteration
            calls_needed = int(total_perturbed_params) + 2 * int(total_perturbed_params)
            if not check_function_call_budget(f.calls, calls_needed, max_function_calls, verbose):
                if verbose:
                    print(f"Exiting with last computed derivatives at {f.calls} function calls.")
                return h_opt, deriv_opt

            # Compute the finite differences and save central_fd for potential early exit
            forward_fd = jacobian(f, x, h_i, f0=f0, method="forward", perturbation_flags=perturbation_flags, *args, **kwargs)
            central_fd = jacobian(f, x, h_i, method="central", perturbation_flags=perturbation_flags, *args, **kwargs)
            print(f'forward_fd: {forward_fd}')
            print(f'central_fd: {central_fd}')

            # Compute error arrays
            epsilon_t_all = truncation_error_estimate(forward_fd, central_fd)
            epsilon_r_all = rounding_error_estimate(f, x, machine_epsilon, h_i, f0=f0, *args, **kwargs)

            # Compute the truncation and roundoff error to optimize to
            if optimize_max_gradient == True:
                indices, epsilon_t = filter_by_abs_max(central_fd, epsilon_t_all)
                indices, epsilon_r = filter_by_abs_max(central_fd, epsilon_r_all)
            else:
                epsilon_t = np.linalg.norm(epsilon_t_all, ord=p_norm_order, axis=1)
                epsilon_r = np.linalg.norm(epsilon_r_all, ord=p_norm_order, axis=1)
            
            # Compute total error
            total_epsilon = epsilon_t + epsilon_r

            # Update the current global error ratio
            current_error_ratio = error_ratio(epsilon_t, epsilon_r) # Returns a 1xm array where m is nvars

            # Print the algorithm progression
            if verbose:
                print(f'Iteration: {iters:^3} | Number of function calls: {f.calls:^3} | Global error ratio: {current_error_ratio} | Step size: {h_i} ')

            # Store the step size if it is within the bounds
            for idx, err_ratio in enumerate(current_error_ratio):
                if (lower_tol < err_ratio < upper_tol):
                    h_opt[idx] = h_i[idx]

                    # Assign the corresponding derivative for the perturbed variable and store the value
                    single_perturbed_flags = np.zeros(nvars)
                    single_perturbed_flags[idx] = 1
                    deriv_opt[idx, :] = central_fd[idx, :]

                    # Update perturbation flags to stop perturbing variable that already has an optimal step size assigned
                    perturbation_flags[idx] = 0
            
            # Exit if all perturbed variables have an assigned optimal step size
            if np.all(h_opt[perturbed_indices] != 0) and np.all(deriv_opt[perturbed_indices] != 0):
                if verbose == True:
                    print(f'All optimal step sizes found for each variable in {f.calls:^3} function calls.')
                if progress_data == True:
                    f_calls_data = np.append(f_calls_data, f.calls)
                    h_data = np.vstack((h_data, h_opt))
                    deriv_data = np.append(deriv_data, [deriv_opt], axis=0)
                    truncation_error_data = np.vstack((truncation_error_data, epsilon_t))
                    roundoff_error_data = np.vstack((roundoff_error_data, epsilon_r))
                    total_error_data = np.vstack((total_error_data, total_epsilon))
                    truncation_error_all_data = np.append(truncation_error_all_data, [epsilon_t_all], axis=0)
                    roundoff_error_all_data = np.append(roundoff_error_all_data, [epsilon_r_all], axis=0)
                return h_opt, deriv_opt

            if progress_data == True:
                f_calls_data = np.append(f_calls_data, f.calls)
                h_data = np.vstack((h_data, h_i))
                deriv_data = np.append(deriv_data, [central_fd], axis=0)
                truncation_error_data = np.vstack((truncation_error_data, epsilon_t))
                roundoff_error_data = np.vstack((roundoff_error_data, epsilon_r))
                total_error_data = np.vstack((total_error_data, total_epsilon)) 
                truncation_error_all_data = np.append(truncation_error_all_data, [epsilon_t_all], axis=0)
                roundoff_error_all_data = np.append(roundoff_error_all_data, [epsilon_r_all], axis=0)

            # Check if all the step sizes didn't change and break
            if np.allclose(h_opt, h_i):
                return h_opt, deriv_opt

            else:

                # Find indices where h_opt == 0
                zero_indices = np.where(h_opt == 0)[0]

                # Update step sizes where h_opt == 0
                h_i_plus_1 = h_opt
                for idx in zero_indices:

                    # Update the step sizes where h_opt is nonzero
                    h_i_plus_1[idx] = update_step_size(h_i[idx], current_error_ratio[idx], target_ratio)

                # If the step sizes are the same as the last tested step size, then break
                for idx, h in enumerate(h_i_plus_1):
                    
                    if h == h_i[idx]:

                        # Store the step size
                        h_opt[idx] = h

                    else:
                        
                        # If the step size is beyond the specified limits, save the step sizes and break
                        if h >= h_max[idx]:
                            h_opt[idx] = h_max[idx]

                        elif h <= h_min[idx]:
                            h_opt[idx] = h_min[idx]

                # Check if we have budget for final jacobian call
                calls_needed = 2 * int(np.sum(perturbation_flags))
                if not check_function_call_budget(f.calls, calls_needed, max_function_calls, verbose):
                    # Use last computed central_fd for any variables that don't have derivatives yet
                    if central_fd is not None:
                        perturbed_indices = np.where(perturbation_flags == 1)[0].tolist()
                        for idx in perturbed_indices:
                            if np.all(deriv_opt[idx, :] == 0):
                                deriv_opt[idx, :] = central_fd[idx, :]
                    # Return last computed derivatives
                    if verbose:
                        print(f"Exiting with last computed derivatives at {f.calls} function calls.")
                    return h_opt, deriv_opt

                # Only call jacobian if there are variables left to perturb
                if np.sum(perturbation_flags) > 0:
                    last_derivs = jacobian(f, x, h_opt, method="central", perturbation_flags=perturbation_flags, *args, **kwargs)
                    perturbed_indices = np.where(perturbation_flags == 1)[0].tolist()
                    deriv_opt[perturbed_indices, :] = last_derivs[perturbed_indices, :]
                
                # Update before looping        
                h_i = h_i_plus_1
            
            # Update the iters
            iters += 1

        # Check which conditions were met after loop
        if not (f.calls <= max_function_calls) and (verbose == True):
            print(f"Maximum number of function calls surpassed. Exiting with last tested step size: {h_i}")
        elif not (iters <= max_iters) and (verbose == True):
            print(f"Maximum number of iterations surpassed. Exiting with last tested step size: {h_i}")
        elif (verbose == True):
            print("Target error ratio met for all perturbed variables successfully.")

        return h_opt, deriv_opt
    
    # Using try and finally to optionally export progress data
    finally:
        if progress_data == True:
            np.savez(progress_filename, f_calls=f_calls_data, h=h_data, deriv=deriv_data,
                     epsilon_t=truncation_error_data, epsilon_r=roundoff_error_data, total_epsilon=total_error_data,
                     epsilon_t_all=truncation_error_all_data, epsilon_r_all=roundoff_error_all_data)
