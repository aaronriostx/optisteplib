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