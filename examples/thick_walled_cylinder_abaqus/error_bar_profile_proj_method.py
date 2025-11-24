import numpy as np
import optistep as opti 
import matplotlib.pyplot as plt

from pathlib import Path

data = np.load('autodx_progress_data.npz')

deriv_profile = data['deriv'][:, 0][0]
TE_deriv_norm = data['TE'][0, 0]
RE_deriv_norm = data['RE'][0, 0]

error_profile = np.ones(len(deriv_profile))*(TE_deriv_norm + RE_deriv_norm)

# Lets plot the derivative profile 
r_points = np.linspace(10, 20, num=21, endpoint=True)

# Create the plot with error bars
plt.figure(figsize=(4,4), dpi=300)

plt.errorbar(r_points, deriv_profile, yerr=error_profile,
             ecolor='purple')

plt.xlabel('Radial cooordinate, $r$ [m]')
plt.yscale('log')
plt.savefig('error_profile.png')
