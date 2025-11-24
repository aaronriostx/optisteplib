import numpy as np
import optistep as opti 
import matplotlib.pyplot as plt

from pathlib import Path

projection_method_error_history = np.load('projection_method_progress_data.npz')
f_calls_projection_method, error_norm_projection_method, h_projection_method  = projection_method_error_history['f_calls'], projection_method_error_history['TE'], projection_method_error_history['h']

data = np.load('projection_method_progress_data.npz')

deriv_profile = data['deriv'][:, 0][0]
TE_deriv_norm = data['TE'][0, 0]
RE_deriv_norm = data['RE'][0, 0]

error_profile = np.ones(len(deriv_profile))*(TE_deriv_norm + RE_deriv_norm)

# Lets plot the derivative profile 
r_points = np.linspace(10, 20, num=21, endpoint=True)

# Create the plot with error bars
plt.figure(figsize=(4,4), dpi=300)

plt.scatter(ax.scatter(r_points, deriv_profile, marker='s', facecolors='none', edgecolors='purple')
plt.errorbar(r_points, deriv_profile, yerr=error_profile, fmt='o', capsize=5, capthick=2, 
             ecolor='red', elinewidth=2)

plt.xlabel('Radial cooordinate, $r$ [m]')
plt.savefig('error_profile.png')
