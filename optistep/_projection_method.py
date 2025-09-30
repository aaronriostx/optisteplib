#! /usr/bin/env python

import sys

import numpy as np
import pandas as pd

from ._finite_differences import *
from ._utils import call_counter

def projection_method(f, x, h_range=None, target_ratio=100, 
                machine_epsilon=np.finfo(float).eps, max_iters=100,
                max_function_calls=100, p_norm_order=2, verbose=False, *args, **kwargs):
    """Runs the projection method algorithm to determine optimal step size for first derivative of a function

    :param callable f: The function to differentiate.
    :param float x: Evaluation point passed into the function
    :param float h0: (Optional) User-defined initial step size (Default: x*(machine_epsilon**(1/3)))
    :param array h_range: (Optional) Range for acceptable tested step sizes (Default: h0*np.array([1e-3, 1e3]))
    :param float target_ratio: (Optional) Target ratio between truncation and roundoff error estimates (Default: 100)
    :param float machine_epsilon: (Optional) Floating-point decimal precision (Default: 2**(-53))
    :param int max_iters: (Optional) Number of maximum iterations to find optimal step size (Default: 100)
    :param int max_function_calls: (Optional) Maximum number of function calls for the algorithm (Default: 100).
    :param int p_norm_order: Order of the error p-norm. Defaults to L2 norm (Default: 2)
    :param boolean verbose: (Optional) Prints algorithm progression to console (Default: False)

    :returns: h_opt, first_order_FD_derivative
    """