#! /usr/bin/env python

import sys

from ._finite_differences import *
from ._utils import call_counter, compute_minimum_function_calls, MaxCallsExceeded, check_function_call_budget, filter_by_abs_max
from ._autodx import t_error_estimate, t_error_slope

np.seterr(divide='ignore', invalid='ignore')

def initial_large_step_size(x, scale_factor, method, condition_error):
    """
    Calculates the initial large step size based on the input value(s) and a scale factor.

    :param float or array-like x: Input value(s) for which the initial step size is calculated (float or array-like).
    :param float scale_factor: Scale-factor for a step size tested in the truncation region
    :param string method: Finite difference sampling method (Default: 'central')

    :returns float or array-like h0: The initial step size calculated as a power of 2.
    """
    if method == 'central':
        h0 = scale_factor * np.abs(np.sqrt(x**2 + 1e-5)) * (condition_error**(1/3))
    elif method == 'forward':
        h0 = scale_factor * np.abs(np.sqrt(x**2 + 1e-5)) * (np.sqrt(condition_error))
    else:
        raise ValueError(f"Invalid finite difference method: '{method}'. Must be 'central' or 'forward'.")
    
    return h0

def roundoff_error_estimate(f0, machine_epsilon, condition_error, h, method):

    if method == 'central':
        F_epsilon = np.abs(f0)
        F_delta = 0.5 * np.abs(f0)
    elif method == 'forward':
        F_epsilon = 2 * np.abs(f0)
        F_delta = np.abs(f0)
    else:
        raise ValueError(f"Invalid finite difference method: '{method}'. Must be 'central' or 'forward'.")
    d = 1
    RE = (condition_error*F_epsilon + machine_epsilon*F_delta)/(h[:, None]**(d))
    
    return RE

def projected_h_opt(Cn, RE, machine_epsilon, condition_error, h, method):

    if method == 'central':
        d = 1
        n = 2
    elif method == 'forward':
        d = 1
        n = 1
    else:
        raise ValueError(f"Invalid finite difference method: '{method}'. Must be 'central' or 'forward'.")

    h_opt_proj = ((d/n) * (1/np.abs(Cn)) * (RE)*h**(d))**(1/(n+d))
    return h_opt_proj

def projection_method(f, x, method='central', h_range=None, target_ratio=100, 
                machine_epsilon=np.finfo(float).eps, max_iters=100, TE_tol=0.01,
                max_function_calls=100, p_norm_order=2, scale_factor=1e3, condition_error=np.finfo(float).eps, 
                optimize_max_gradient=False, verbose=False, h_limit=2**(-52), step_size_reduction_ratio=0.5,
                perturbation_flags=None, f0=None, progress_data=False, progress_filename='projection_method_progress_data', *args, **kwargs):
    """Runs the projection method algorithm to determine optimal step size for first derivative of a function

    :param callable f: The function to differentiate.
    :param float x: Evaluation point passed into the function
    :param string method: (Optional) Finite difference sampling method (Default: 'central')
    :param float h0: (Optional) User-defined initial step size (Default: x*(machine_epsilon**(1/3)))
    :param array h_range: (Optional) Range for acceptable tested step sizes (Default: h0*np.array([1e-3, 1e3]))
    :param float target_ratio: (Optional) Target ratio between truncation and roundoff error estimates (Default: 100)
    :param float machine_epsilon: (Optional) Floating-point decimal precision (Default: 2**(-53))
    :param int max_iters: (Optional) Number of maximum iterations to find optimal step size (Default: 100)
    :param int max_function_calls: (Optional) Maximum number of function calls for the algorithm (Default: 100).
    :param int p_norm_order: Order of the error p-norm. Defaults to L2 norm (Default: 2).
    :param bool optimize_max_gradient: (Optional) Finds absolute max gradient in array and optimizes against that particular value (Default: False)
    :param bool verbose: (Optional) Prints algorithm progression to console (Default: False)
    :param float h_limit: (Optional) Limit from testing too small of step size (Default: 2**(-52)).
    :param float step_size_reduction_ratio: (Optional) Step size reduction ratio. Typically an inverse power of 2 (Default: 0.5).
    :param array-like perturbation_flags: (Optional) Flags to indicate which input variables to perturb. By default, all input variables are perturbed (Default: np.ones(len(x)))
    :param array-like f0: (Optional) Array containing simulation results for the nominal evaluation. (Default: None)
    :param bool progress_data: (Optional) Exports tested step sizes and corresponding derivatives to .npz file (Default: False).
    :param string progress_filename: (Optional) Prefix for .npz file exported for progress data (Default: projection_method_progress_data).

    :returns: h_opt, first_order_FD_derivative
    """

    # Compute the number of perturbed variables and check perturbation flags
    nvars = x.size

    # Initialize  variables
    iters = 0
    valid_truncation_flag = np.zeros(nvars, dtype=bool)
    d = 1 # Order of derivative

    # Check if perturbation_flags was passed
    if perturbation_flags is None:
        perturbation_flags = np.ones(nvars)
        if verbose == True:
            print('All passed variables flagged to be perturbed')
    else:
        perturbation_flags = np.copy(perturbation_flags)
    perturbed_indices = np.where(perturbation_flags == 1)[0].tolist()
    perturbed_indices_intermediate = np.copy(perturbed_indices)

    # Check number of minimum function evals
    total_perturbed_params = np.sum(perturbation_flags)
    minimum_f_calls = 2*compute_minimum_function_calls(total_perturbed_params, method=method, order=1)
    if max_function_calls <= minimum_f_calls:
        raise ValueError(f"Max function calls is less than the required minimum ({max_function_calls} < {minimum_f_calls})")
    
    # Wrap function with call counter
    f = call_counter(f)

    # Compute the initial step size
    h0 = np.zeros(x.size)
    h0[perturbed_indices] = initial_large_step_size(x, scale_factor, method, condition_error)[perturbed_indices]

    # Initialize optimal step size array
    h_opt = np.zeros(h0.size)

    # Compute the order of accuracy depending on user-defined parameters. Do it only once
    if method=='central':
        n = 2
    elif method=='forward':
        n = 1

    # Check f0 existence. Compute nominal function evaluation before looping
    if f0 is None:
        f0 = f(x, *args, **kwargs)
    else:
        f.calls += 1
    f0 = np.atleast_1d(f0)
    
    # Compute derivatives with initial step size
    if ((method == "backward") or (method == "forward")):
        FD1 = jacobian(f, x, h0, f0=f0, method=method, perturbation_flags=perturbation_flags, *args, **kwargs)
    elif method == "central":
        FD1 = jacobian(f, x, h0, method=method, perturbation_flags=perturbation_flags, *args, **kwargs)

    # Initialize optimal derivatives to store already found optimal step sizes
    deriv_opt = FD1.copy()

    if progress_data == True:
        f_calls_data = np.array([])
        h_data = np.empty((0, nvars))
        deriv_data = np.empty((0, deriv_opt.shape[0], deriv_opt.shape[1]))
        truncation_error_data = np.empty((0, nvars))
        roundoff_error_data = np.empty((0, nvars))
        truncation_error_all_data = np.empty((0, deriv_opt.shape[0], deriv_opt.shape[1]))
        roundoff_error_all_data = np.empty((0, deriv_opt.shape[0], deriv_opt.shape[1]))

    # Initialize state-dependent variables
    Cn = np.zeros((nvars, deriv_opt.shape[1]))
    TE = np.zeros((nvars, deriv_opt.shape[1]))
    TE_prev = np.zeros((nvars, deriv_opt.shape[1]))
    TE_norm = np.zeros(nvars)
    Cn_norm = np.zeros(nvars)
    
    # Using try and finally to optionally export progress data
    try:
        # Start loop based on number of iterations
        while (iters <= max_iters) and (f.calls <= max_function_calls):

            # Compute the next step size for each perturbed variable
            h1 = step_size_reduction_ratio*h0
        
            # Check if the step sizes are not smaller than machine precision
            if (np.any(h0[perturbed_indices] <= h_limit)) or (np.any(h1[perturbed_indices] <= h_limit)):
                raise ValueError(f'Step sizes (h0,h1) are smaller than {h_limit}. Algorithm terminated.')

            # Check if we have budget for the jacobian call
            if method == "central":
                calls_needed = 2 * int(np.sum(perturbation_flags))
            else:  # forward or backward
                calls_needed = int(np.sum(perturbation_flags))
            if not check_function_call_budget(f.calls, calls_needed, max_function_calls, verbose):
                if verbose:
                    print(f"Exiting with last computed derivatives at {f.calls} function calls.")
                # For variables that haven't found optimal yet, use the last computed values
                zero_indices = np.where(h_opt == 0)[0]
                h_opt[zero_indices] = h0[zero_indices]
                deriv_opt[zero_indices, :] = FD1[zero_indices, :]
                return h_opt, deriv_opt

            # Compute finite difference derivatives and update function calls
            if ((method == "backward") or (method == "forward")):
                FD2 = jacobian(f, x, h1, f0=f0, method=method, perturbation_flags=perturbation_flags, *args, **kwargs)
            elif method == "central":
                FD2 = jacobian(f, x, h1, method=method, perturbation_flags=perturbation_flags, *args, **kwargs)

            # Compute the truncation error and condition error estimate. (TE=Cn*h**n)
            TE_temp, Cn_temp = t_error_estimate(FD1, FD2, h0, step_size_reduction_ratio, n)
            Cn[perturbed_indices_intermediate, :] = Cn_temp[perturbed_indices_intermediate, :]
            TE[perturbed_indices_intermediate, :] = TE_temp[perturbed_indices_intermediate, :]

            # Compute the truncation and roundoff error to optimize to
            if optimize_max_gradient == True:
                indices, Cn_norm_temp = filter_by_abs_max(FD1, Cn)
                indices, TE_norm_temp = filter_by_abs_max(FD1, TE)
                Cn_norm[perturbed_indices_intermediate] = Cn_norm_temp[perturbed_indices_intermediate]
                TE_norm[perturbed_indices_intermediate] = TE_norm_temp[perturbed_indices_intermediate]
            else:
                # Compute the norm of the truncation error for each row in the truncation error array
                Cn_norm[perturbed_indices_intermediate] = np.linalg.norm(Cn, ord=p_norm_order, axis=1)[perturbed_indices_intermediate]
                TE_norm[perturbed_indices_intermediate] = np.linalg.norm(TE, ord=p_norm_order, axis=1)[perturbed_indices_intermediate]

            # Compute the truncation error slope
            slope_TE = t_error_slope(TE, TE_prev, h0, h1)

            # Compute the minimum slope deviation from order of accuracy, n
            slope_deviation = np.min(np.abs(slope_TE-n), axis=1)
            slope_deviation = np.atleast_1d(slope_deviation)

            # Check how close the truncation error slope is to n for each perturbed variable
            truncation_flag_indices = np.where(slope_deviation <= TE_tol)[0]
            empty_flag = np.size(truncation_flag_indices)
            if empty_flag:
                for te_idx in truncation_flag_indices:
                    if np.all(slope_deviation[te_idx] <= TE_tol) and (valid_truncation_flag[te_idx] == False):
                        valid_truncation_flag[te_idx] = True
                        if verbose == True:
                            print('Valid truncation region detected...')
                            print(f'Valid truncation flags: {valid_truncation_flag}')

                        # Compute the roundoff error estimate at the same step size
                        RE = roundoff_error_estimate(f0, machine_epsilon, condition_error, h0, method)

                        if optimize_max_gradient == True:
                            indices, RE_norm = filter_by_abs_max(FD1, RE)
                        else:
                            # Compute the norm of the roundoff error for each row in the roundoff error array
                            RE_norm = np.linalg.norm(RE, ord=p_norm_order, axis=1)

                        # Project the optimal step size location
                        h_opt[te_idx] = projected_h_opt(Cn_norm, RE_norm, machine_epsilon, condition_error, h0, method)[te_idx]

                        # Check if we have budget for computing the derivative at h_opt
                        if method == "central":
                            calls_needed = 2  # Only perturbing one variable
                        else:
                            calls_needed = 1
                        if not check_function_call_budget(f.calls, calls_needed, max_function_calls, verbose):
                            if verbose:
                                print(f"Exiting with last computed derivatives at {f.calls} function calls.")
                            
                            # Use last computed derivative for this variable since we can't evaluate at h_opt
                            deriv_opt[te_idx, :] = FD1[te_idx, :]

                            # Fill in any other zeros with last computed values
                            zero_indices = np.where(h_opt == 0)[0]
                            h_opt[zero_indices] = h0[zero_indices]
                            deriv_opt[zero_indices, :] = FD1[zero_indices, :]
                            return h_opt, deriv_opt

                        # Compute the corresponding derivative for the perturbed variable and store the value
                        single_perturbed_flags = np.zeros(x.size)
                        single_perturbed_flags[te_idx] = 1
                        if ((method == "backward") or (method == "forward")):
                            deriv_opt[te_idx, :] = jacobian(f, x, h_opt, f0=f0, method=method, perturbation_flags=single_perturbed_flags, *args, **kwargs)[te_idx, :]
                        elif method == "central":
                            deriv_opt[te_idx, :] = jacobian(f, x, h_opt, method=method, perturbation_flags=single_perturbed_flags, *args, **kwargs)[te_idx, :]

                        # Check if we have budget for computing derivative at smaller step size
                        if method == "central":
                            calls_needed = 2
                        else:
                            calls_needed = 1
                        if not check_function_call_budget(f.calls, calls_needed, max_function_calls, verbose):
                            if verbose:
                                print(f"Exiting with last computed derivatives at {f.calls} function calls.")
                            # deriv_opt[te_idx] is already set from previous computation
                            # Fill in any other zeros with last computed values
                            zero_indices = np.where(h_opt == 0)[0]
                            h_opt[zero_indices] = h0[zero_indices]
                            deriv_opt[zero_indices, :] = FD1[zero_indices, :]
                            return h_opt, deriv_opt

                        # Compute derivative at smaller step size to get estimate of truncation error
                        deriv_opt_plus_1 = deriv_opt.copy()
                        h_opt_plus_1 = h_opt*step_size_reduction_ratio

                        if ((method == "backward") or (method == "forward")):
                            deriv_opt_plus_1[te_idx, :] = jacobian(f, x, h_opt_plus_1, f0=f0, method=method, perturbation_flags=single_perturbed_flags, *args, **kwargs)[te_idx, :]
                        elif method == "central":
                            deriv_opt_plus_1[te_idx, :] = jacobian(f, x, h_opt_plus_1, method=method, perturbation_flags=single_perturbed_flags, *args, **kwargs)[te_idx, :]
                        
                        TE_opt, Cn_opt = t_error_estimate(deriv_opt, deriv_opt_plus_1, h_opt, step_size_reduction_ratio, n)

                        if optimize_max_gradient == True:
                            _, Cn_opt_norm = filter_by_abs_max(FD1, Cn_opt)
                            _, TE_opt_norm = filter_by_abs_max(FD1, TE_opt)
                        else:
                            Cn_opt_norm = np.linalg.norm(Cn_opt, ord=p_norm_order, axis=1)
                            TE_opt_norm = np.linalg.norm(TE_opt, ord=p_norm_order, axis=1)
                       
                        # Save the truncation error for the particular derivative
                        TE_norm[te_idx] = TE_opt_norm[te_idx]
                        TE[te_idx, :] = TE_opt[te_idx, :]
                        Cn[te_idx, :] = Cn_opt[te_idx, :]

                        # Update perturbation flags to stop perturbing variable that already has an optimal step size assigned
                        perturbation_flags[te_idx] = 0
                        perturbed_indices_intermediate = np.where(perturbation_flags == 1)[0].tolist()

                        # Update h0 now that we have the optimal step size
                        h0[te_idx] = h_opt[te_idx]

            if verbose == True:
                print(f'Iteration: {iters:^3} | Number of function calls: {f.calls:^3} | Truncation error norm: {TE_norm} | Min slope deviation: {slope_deviation}  | Step size: {h0} ')

            # Exit if all perturbed variables have an assigned optimal step size
            if np.all(h_opt[perturbed_indices] != 0):
                if verbose == True:
                    print(f'All optimal step sizes found for each variable in {f.calls:^3} function calls.')

                if progress_data == True:
                    f_calls_data = np.append(f_calls_data, f.calls)
                    h_data = np.vstack([h_data, h_opt])
                    deriv_data = np.append(deriv_data, [deriv_opt], axis=0)
                    truncation_error_data = np.vstack((truncation_error_data, TE_norm))
                    roundoff_error_data = np.vstack((roundoff_error_data, RE_norm))
                    truncation_error_all_data = np.append(truncation_error_all_data, [TE], axis=0)
                    roundoff_error_all_data = np.append(roundoff_error_all_data, [RE], axis=0)

                # Exit algorithm
                return h_opt, deriv_opt

            if progress_data == True:
                f_calls_data = np.append(f_calls_data, f.calls)
                h_data = np.vstack((h_data, h0))
                deriv_data = np.append(deriv_data, [deriv_opt], axis=0)
                truncation_error_data = np.vstack((truncation_error_data, TE_norm))
                truncation_error_all_data = np.append(truncation_error_all_data, [TE], axis=0)
                try:
                    roundoff_error_data = np.vstack((roundoff_error_data, RE_norm))
                    roundoff_error_all_data = np.append(roundoff_error_all_data, [RE], axis=0)
                except:
                    RE_norm = np.zeros((1, nvars))
                    RE = np.zeros((FD1.shape[0], FD1.shape[1]))
                    roundoff_error_data = np.vstack((roundoff_error_data, RE_norm))
                    roundoff_error_all_data = np.append(roundoff_error_all_data, [RE], axis=0)
            
            # Update the step size and go back to beginnning
            h0[perturbed_indices_intermediate] = h1[perturbed_indices_intermediate]
            FD1[perturbed_indices_intermediate, :] = FD2[perturbed_indices_intermediate, :]

            # Update iters and TE error variables
            iters += 1
            TE_prev[perturbed_indices_intermediate, :] = TE[perturbed_indices_intermediate, :]

        # Out of the while loop means that some of the perturbed variables do not have an optimal step size
        # Replace 0 entries in h_opt and deriv_opt with last tested step sizes
        zero_h_values_indices = np.where(h_opt == 0)[0].tolist()
        h_opt[zero_h_values_indices] = h1[zero_h_values_indices]

        zero_deriv_indices = np.all(deriv_opt == 0, axis=1)
        deriv_opt[zero_deriv_indices] = FD2[zero_deriv_indices]

        # Check which conditions were met after loop
        if not (f.calls <= max_function_calls) and (verbose == True):
            print(f"Maximum number of function calls surpassed. Exiting with step size: {h_opt}")
        elif not (iters <= max_iters) and (verbose == True):
            print(f"Maximum number of iterations surpassed. Exiting with step size: {h_opt}")
        elif (verbose == True):
            print("Optimal step sizes found for all perturbed variables successfully.")

        return h_opt, deriv_opt
    
    # Using try and finally to optionally export progress data
    finally:
        if progress_data == True:
            np.savez(progress_filename, f_calls=f_calls_data, h=h_data, deriv=deriv_data,
                     TE=truncation_error_data, RE=roundoff_error_data,
                     TE_all=truncation_error_all_data, RE_all=roundoff_error_all_data)
