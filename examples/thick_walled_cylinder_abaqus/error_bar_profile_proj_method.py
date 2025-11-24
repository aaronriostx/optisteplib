import numpy as np
import optistep as opti 
import matplotlib.pyplot as plt

from pathlib import Path

# Read data. Lets just look at truncation errors
curtis_reid_error_history = np.load('curtis_reid_progress_data.npz')
f_calls_curtis_reid, error_norm_curtis_reid, h_curtis_reid = curtis_reid_error_history['f_calls'], curtis_reid_error_history['epsilon_t'], curtis_reid_error_history['h']

gill_murray_error_history = np.load('gill_murray_progress_data.npz')
f_calls_gill_murray, error_norm_gill_murray, h_gill_murray = gill_murray_error_history['f_calls'], gill_murray_error_history['TE'], gill_murray_error_history['h']

auto_dx_error_history = np.load('autodx_progress_data.npz')
f_calls_autodx, error_norm_autodx, h_auto_dx = auto_dx_error_history['f_calls'], auto_dx_error_history['TE'], auto_dx_error_history['h']

projection_method_error_history = np.load('projection_method_progress_data.npz')
f_calls_projection_method, error_norm_projection_method, h_projection_method  = projection_method_error_history['f_calls'], projection_method_error_history['TE'], projection_method_error_history['h']


