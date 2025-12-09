import numpy as np
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings('ignore')

from compute_twc_derivatives import E, nu, ri, ro, pi, sigma_y, consistent_time_array

# Define the parameters
PARAMS = np.array([E, nu, ri, ro, pi, sigma_y])

# Import .npz derivative results
curtis_reid_derivs = np.load('twc_derivatives_curtis_reid.npz')
gill_murray_derivs = np.load('twc_derivatives_gill_murray.npz')
auto_dx_derivs = np.load('twc_derivatives_auto_dx.npz')
proj_method_derivs = np.load('twc_derivatives_projection_method.npz')

combined_derivs = [curtis_reid_derivs, gill_murray_derivs, auto_dx_derivs, proj_method_derivs]
labels = ["Curtis-Reid", "Gill-Murray", "AutoDX", "Proj. Method"]
nvars = curtis_reid_derivs['derivatives'].shape[0]

# Abs. max radial displacement from nominal analysis
abs_max = 0.0033 # Hard-coded

# Figure: normalized sensitivity w.r.t sigma_y vs. time
plt.figure(figsize=(4, 4))
for idx, method in enumerate(combined_derivs):
    deriv = method[-1, :]
    sensitivity = (sigma_y/abs_max)*deriv
    plt.plot(consistent_time_array, sensitivity, label=labels[idx])

plt.xlabel('Time [s]')
plt.ylabel(r'$S_{\sigma_{y}}^{u_{r}(r=r_{i})}$')
plt.legend()
plt.tight_layout()
plt.savefig('sensitivity_wrt_sigma_y.png', dpi=300)
