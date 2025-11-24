import numpy as np
import optistep as opti 
import matplotlib.pyplot as plt

from pathlib import Path

projection_method_error_history = np.load('projection_method_progress_data.npz')
f_calls_projection_method, error_norm_projection_method, h_projection_method  = projection_method_error_history['f_calls'], projection_method_error_history['TE'], projection_method_error_history['h']

print(error_norm_projection_method)
