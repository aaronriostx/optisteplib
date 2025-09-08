import numpy as np

# Generic first-order finite differences for f'(x)
def forward_fd_diff(func, x, h):
    return (func(x+h)-func(x))/h

def backward_fd_diff(func, x, h):
    return (func(x)-func(x-h))/h

def central_fd_diff(func, x, h):
    return (func(x+h) - func(x-h))/(2*h)

# 2nd-order central difference derivative for Gill Murray
def central_difference_2nd_order(f, x, hs):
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