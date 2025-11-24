import numpy as np
import optistep as opti 
import matplotlib.pyplot as plt

from pathlib import Path

data = np.load('autodx_progress_data.npz')

# Lets plot the derivative profile 
r_points = np.linspace(10, 20, num=21, endpoint=True)

# Create the plot with error bars
plt.figure(figsize=(4,4), dpi=300)

deriv_profile = data['deriv'][:, 0][0]
TE_deriv_norm = data['TE'][0, 0]
error_profile = np.ones(len(deriv_profile))*(TE_deriv_norm)

plt.errorbar(r_points, deriv_profile, yerr=error_profile,
             fmt='x-', color='black', 
             markerfacecolor='orange', markeredgecolor='orange',
             ecolor='orange', capsize=5, capthick=2, 
             elinewidth=2, alpha=0.9)

plt.xlabel('Radial cooordinate, $r$ [m]')
plt.tight_layout()
plt.savefig('error_profile_iter_0.png')

plt.clf()
deriv_profile = data['deriv'][:, 0][1]
TE_deriv_norm = data['TE'][1, 0]
error_profile = np.ones(len(deriv_profile))*(TE_deriv_norm)

plt.errorbar(r_points, deriv_profile, yerr=error_profile,
             fmt='x-', color='black', 
             markerfacecolor='orange', markeredgecolor='orange',
             ecolor='orange', capsize=5, capthick=2, 
             elinewidth=2, alpha=0.9)

plt.xlabel('Radial cooordinate, $r$ [m]')
plt.tight_layout()
plt.savefig('error_profile_iter_1.png')

plt.clf()
deriv_profile = data['deriv'][:, 0][-1]
TE_deriv_norm = data['TE'][-1, 0]
error_profile = np.ones(len(deriv_profile))*(TE_deriv_norm)

plt.errorbar(r_points, deriv_profile, yerr=error_profile,
             fmt='x-', color='black', 
             markerfacecolor='orange', markeredgecolor='orange',
             ecolor='orange', capsize=5, capthick=2, 
             elinewidth=2, alpha=0.9)

plt.xlabel('Radial cooordinate, $r$ [m]')
plt.tight_layout()
plt.savefig('error_profile_last_iter.png')
