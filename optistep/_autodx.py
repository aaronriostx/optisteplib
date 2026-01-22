#! /usr/bin/env python

import sys

from ._finite_differences import *
from ._utils import call_counter, compute_minimum_function_calls, MaxCallsExceeded, check_function_call_budget, filter_by_abs_max

np.seterr(divide='ignore', invalid='ignore')

def initial_step_size_ADX(x, eps):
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
    Cn = TE_estimate/(h_i[:, None]**(n))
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
    try:
        slope_TE = np.abs(np.log(TE_2/TE_1)/np.log(h2[:, None]/h1[:, None]))
    except ZeroDivisionError:
        slope_TE = 0
    
    # Replace nans with 0's
    slope_TE = np.nan_to_num(slope_TE, copy=True, nan=0.0, posinf=None, neginf=None)

    return slope_TE

def order_of_accuracy(order, d, method):
    """
    Function that returns the order of accuracy (n) from the (Generalized Finite Difference) gfd method

    :param int order: The truncation order for the gfd method.
    :param int d: The order of the derivative
    :param string method: Finite difference method

    :returns int n: The order of accuracy for the finite difference derivative of order (d) and gfd truncation order (order).
    """

    # Check distribution
    if (method == 'forward') or (method == 'backward'):
        n = int(order - d + 1)
    elif (method == 'both'):
        if (order - d) % 2 == 0:
            n = int(order - d + 2)
        else:
            n = int(order - d + 1)
    elif (method == 'mixed'):
        raise ValueError('distribution not supported, please choose another finite difference method')

    return n

def auto_dx(f, x, method='central', eps=1e-3, t=0.5,
         TE_tol=0.01, max_iters=100, max_function_calls=100, desired_TE_error=None,
         p_norm_order=2, optimize_max_gradient=False, verbose=False, h_limit=2**(-52),
         perturbation_flags=None, f0=None, progress_data=False, progress_filename='autodx_progress_data', *args, **kwargs):
    """
    Implements an iterative AutoDX-like algorithm to compute the optimize step size,
    and corresponding truncation error estimate for a given function 'f'.

    :param callable f: The function to differentiate.
    :param float or array-like  x: Input value(s) at which the derivative is evaluated.
    :param string method: (Optional) Finite difference sampling method (Default: 'central')
    :param float eps: (Optional) Small positive constant used to compute the initial step size (Default: 1e-3).
    :param float t: (Optional) Step size reduction ratio. Typically an inverse power of 2 (Default: 0.5).
    :param float TE_tol: (Optional) Tolerance for truncation error slope (Default: 0.01).
    :param int max_iters: (Optional) Maximum number of iterations for the algorithm (Default: 100).
    :param int max_function_calls: (Optional) Maximum number of function calls for the algorithm (Default: 100).
    :param float or None desired_TE_error: (Optional) Desired truncation error threshold (Default: None).
    :param int p_norm_order: Order of the error p-norm. Defaults to L2 norm (Default: 2)
    :param bool optimize_max_gradient: (Optional) Finds absolute max gradient in array and optimizes against that particular value (Default: False)
    :param bool verbose: (Optional) Prints algorithm progression to console (Default: False).
    :param float h_limit: (Optional) Limit to prevent step sizes smaller than a specified precision. (Default: 2**(-52))
    :param array-like perturbation_flags: (Optional) Flags to indicate which input variables to perturb. By default, all input variables are perturbed (Default: np.ones(len(x)))
    :param array-like f0: (Optional) Array containing simulation results for the nominal evaluation. (Default: None)
    :param bool progress_data: (Optional) Exports tested step sizes and corresponding derivatives to .npz file (Default: False).
    :param string progress_filename: (Optional) Prefix for .npz file exported for progress data (Default: autodx_progress_data).

    :returns: h_opt, FD_derivative
    """

    # Initialize  variables
    iters = 0
    valid_truncation_flag = np.zeros(x.size, dtype=bool)
    d = 1 # Order of derivative
    TE_prev = 0

    # Compute the number of perturbed variables and check perturbation flags
    nvars = x.size

    # Check if perturbation_flags was passed
    if perturbation_flags is None:
        perturbation_flags = np.ones(nvars)
        if verbose == True:
            print('All passed variables flagged to be perturbed')
    else:
        perturbation_flags = np.copy(perturbation_flags)
    perturbed_indices = np.where(perturbation_flags == 1)[0].tolist()

    # Check number of minimum function evals
    total_perturbed_params = np.sum(perturbation_flags)
    minimum_f_calls = 2*compute_minimum_function_calls(total_perturbed_params, method=method, order=1)
    if max_function_calls <= minimum_f_calls:
        raise ValueError(f"Max function calls is less than the required minimum ({max_function_calls} < {minimum_f_calls})")

    # Wrap function with call counter
    f = call_counter(f)

    # Compute the initial step size
    h0 = np.zeros(x.size)
    h0[perturbed_indices] = initial_step_size_ADX(x, eps)[perturbed_indices]

    # Initialize optimal step size array
    h_opt = np.zeros(h0.size)

    # Compute the order of accuracy depending on user-defined parameters. Do it only once
    if method=='central':
        n = 2
    elif (method=='forward') or (method=='backward'):
        n = 1

    # Check f0 existence. Compute nominal function evaluation before looping
    if (f0 is None) and ((method == "backward") or (method == "forward")):
        f0 = f(x, *args, **kwargs)
        f0 = np.atleast_1d(f0)
    elif ((method == "backward") or (method == "forward")):
        f.calls += 1
        f0 = np.atleast_1d(f0)
    
    # Compute derivatives with initial step size
    if ((method == "backward") or (method == "forward")):
        FD1 = jacobian(f, x, h0, f0=f0, method=method, perturbation_flags=perturbation_flags, *args, **kwargs)
    elif method == "central":
        FD1 = jacobian(f, x, h0, method=method, perturbation_flags=perturbation_flags, *args, **kwargs)

    # Initialize optimal derivatives to store already found optimal step sizes
    deriv_opt = np.zeros(FD1.shape)

    if progress_data == True:
        f_calls_data = np.array([])
        h_data = np.empty((0, nvars))
        deriv_data = np.empty((0, deriv_opt.shape[0], deriv_opt.shape[1]))
        truncation_error_data = np.empty((0, nvars))
        truncation_error_all_data = np.empty((0, deriv_opt.shape[0], deriv_opt.shape[1]))

    # Using try and finally to optionally export progress data
    try:
        # Start loop based on number of iterations
        while (iters <= max_iters) and (f.calls <= max_function_calls):

            # Compute the next step size for each perturbed variable
            h1 = t*h0

            # Check if the step sizes are not smaller than machine precision
            if (np.any(h0[perturbed_indices] <= h_limit)) or (np.any(h1[perturbed_indices] <= h_limit)):

                # Print error statement and exit algorithm
                print(f'Step sizes (h0,h1) are smaller than {h_limit}. Algorithm terminated.')
                break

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
            TE, Cn = t_error_estimate(FD1, FD2, h0, t, n)

            # Compute the truncation and roundoff error to optimize to
            if optimize_max_gradient == True:
                indices, TE_norm = filter_by_abs_max(FD1, TE)
            else:                
                # Compute the norm of the truncation error for each row in the truncation error array
                TE_norm = np.linalg.norm(TE, ord=p_norm_order, axis=1)

            # Compute the truncation error slope
            slope_TE = t_error_slope(TE, TE_prev, h0, h1)

            # Compute the minimum slope deviation from order of accuracy, n
            slope_deviation = np.min(np.abs(slope_TE-n), axis=1)
            slope_deviation = np.atleast_1d(slope_deviation)

            if verbose == True:
                print(f'Iteration: {iters:^3} | Number of function calls: {f.calls:^3} | Truncation error norm: {TE_norm} | Min slope deviation: {slope_deviation}  | Step size: {h0} ')
            
            if progress_data == True:
                f_calls_data = np.append(f_calls_data, f.calls)
                h_data = np.vstack((h_data, h0))
                deriv_data = np.append(deriv_data, [FD1], axis=0)
                truncation_error_data = np.vstack((truncation_error_data, TE_norm))
                truncation_error_all_data = np.append(truncation_error_all_data, [TE], axis=0)

            # Check how close the truncation error slope is to n for each perturbed variable
            truncation_flag_indices = np.where(slope_deviation <= TE_tol)[0]
            empty_flag = np.size(truncation_flag_indices)
            if empty_flag:

                for te_idx in truncation_flag_indices:
                    
                    if np.all(slope_deviation[te_idx] <= TE_tol) and (valid_truncation_flag[te_idx] == False):
                        valid_truncation_flag[te_idx] = True
                        if verbose==True:
                            print('Valid truncation region detected...')
                            print(f'Valid truncation flags: {valid_truncation_flag}')

            # Exit condition for roundoff error detection
            roundoff_flag_indices = np.where(slope_deviation >= TE_tol)[0]
            empty_flag = np.size(roundoff_flag_indices)
            if empty_flag:

                for ro_idx in roundoff_flag_indices:

                    if np.any(slope_deviation[ro_idx] >= TE_tol) and (valid_truncation_flag[ro_idx] == True) and (h_opt[ro_idx] == 0):

                        # Assign optimal step size
                        h_opt[ro_idx] = h0[ro_idx]

                        # Assign the corresponding derivative
                        deriv_opt[ro_idx, :] = FD1[ro_idx, :] 

                        # Update perturbation flags to stop perturbing variable that already has an optimal step size assigned
                        perturbation_flags[ro_idx] = 0

                        if verbose == True:
                            print(f'Roundoff region detected by slope deviation for variable {ro_idx}')
            
            # Exit if all perturbed variables have an assigned optimal step size
            if np.all(h_opt[perturbed_indices] != 0):

                if verbose==True:
                    print(f'All optimal step sizes found for each variable in {f.calls:^3} function calls.')

                # Exit algorithm
                return h_opt, deriv_opt

            # If the desired truncation error is reached, then exit out
            elif np.all(valid_truncation_flag[perturbed_indices] == True) and (desired_TE_error != None) and np.all(TE_norm[perturbed_indices] <= desired_TE_error):

                # Find indicies where h_opt == 0 and replace with last tested step size
                zero_indicies = np.where(h_opt[perturbed_indices] == 0)[0]
                h_opt[zero_indicies] = h1[zero_indicies]

                # Assign derivatives with desired error
                deriv_opt[zero_indicies] = FD1[zero_indicies]

                if verbose==True:
                    print('All truncation error norms are below desired error tolerance.')

                # Exit algorithm
                return h_opt, deriv_opt
                
            else:
                # Update the step size and go back to beginnning
                h0 = h1
                FD1 = FD2

            # Update iters and TE error variables
            iters += 1
            TE_prev = TE
        
        # Check which conditions were met after loop
        if not (f.calls <= max_function_calls) and (verbose == True):
            print(f"Maximum number of function calls surpassed. Exiting with last tested step size: {h_opt}")
        elif not (iters <= max_iters) and (verbose == True):
            print(f"Maximum number of iterations surpassed. Exiting with last tested step size: {h_opt}")
        elif (verbose == True):
            print("Optimal step sizes found for all perturbed variables successfully.")

        # Find indicies where h_opt == 0 and replace with last tested step size
        zero_indicies = np.where(h_opt[perturbed_indices] == 0)[0]
        h_opt[zero_indicies] = h1[zero_indicies]

        zero_deriv_indices = np.all(deriv_opt == 0, axis=1)
        deriv_opt[zero_deriv_indices] = FD1[zero_deriv_indices]

        # Exit algorithm
        return h_opt, deriv_opt
    
    # Using try and finally to optionally export progress data
    finally:
        if progress_data == True:
            np.savez(progress_filename, f_calls=f_calls_data, h=h_data, deriv=deriv_data,
                     TE=truncation_error_data, TE_all=truncation_error_all_data)
