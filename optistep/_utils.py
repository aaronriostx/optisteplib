import yaml
import re

# Call counter
from functools import wraps

def call_counter(func):
    """
    Decorator to count the number of function calls.

    :param callable func: The user-defined function.

    :returns wrapper: The wrapper that contains the current number of function evaluations.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        wrapper.calls += 1
        return func(*args, **kwargs)
    wrapper.calls = 0

    # Add a method to reset the counter
    def reset():
        wrapper.calls = 0

    wrapper.reset_calls = reset
    return wrapper

# Class used to raise when number of function calls are exceeded
class MaxCallsExceeded(Exception):
    """Raised when the number of function calls exceeds the allowed limit."""
    pass

# Substitute parameters in a file
def substitute_params(template_path, output_path, labels, values):
    if len(labels) != len(values):
        raise ValueError("Labels and values must have the same length")

    # Build lookup dictionary internally
    params = {label: value for label, value in zip(labels, values)}

    with open(template_path, "r") as f:
        text = f.read()

    def replacer(match):
        key = match.group(1)
        if key not in params:
            raise KeyError(f"Missing parameter: {key}")
        return str(params[key])

    filled = re.sub(r"@(\w+)@", replacer, text)

    with open(output_path, "w") as f:
        f.write(filled)

def compute_minimum_function_calls(nvars, method, order=1):

    nvars = int(nvars)

    if (method == "forward") or (method == "backward"):
        if order == 1:
            minimum_f_calls = nvars + 1
        elif order == 2:
            minimum_f_calls = ((nvars + 1)*(nvars + 2))/2
    elif method == "central":
        if order == 1:
            minimum_f_calls = (2*nvars) + 1
        elif order == 2:
            minimum_f_calls = (2*nvars)*(nvars + 1) + 1

    return minimum_f_calls

def check_function_call_budget(current_calls, calls_needed, max_calls, verbose=False):
    """
    Check if making additional function calls would exceed the budget.

    :param int current_calls: Current number of function calls made
    :param int calls_needed: Number of additional function calls needed
    :param int max_calls: Maximum allowed function calls
    :param bool verbose: Whether to print a message when budget would be exceeded

    :returns: True if we can proceed, False if we should stop.
    """
    if current_calls + calls_needed > max_calls:
        if verbose:
            print(f"Stopping: would exceed max_function_calls "
                  f"({current_calls} + {calls_needed} > {max_calls})")
        return False
    return True

import numpy as np

def filter_by_abs_max(arr1, arr2):
    """
    Find the column indices of the absolute maximum value in each row of arr1,
    then use those indices to extract corresponding values from arr2.
    
    Parameters:
    -----------
    arr1 : np.array of shape (M, N)
        Array used to determine the indices
    arr2 : np.array of shape (M, N)
        Array to filter using the indices from arr1
    
    Returns:
    --------
    filtered_values : np.array of shape (M,)
        Values from arr2 at the positions of absolute max from arr1
    """
    # Get indices of absolute maximum in each row of arr1
    indices = np.argmax(np.abs(arr1), axis=1)
    
    # Extract corresponding values from arr2
    filtered_values = arr2[np.arange(arr2.shape[0]), indices]
    
    return indices, filtered_values