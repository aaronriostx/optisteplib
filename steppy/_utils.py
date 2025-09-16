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

# @call_counter
# def my_function():
#     # Function logic goes here

# # Example usage
# my_function()
# my_function()
# print(f'The function was called {my_function.call_counter} times.')
