import numpy as np
import optistep as opti 
import matplotlib.pyplot as plt

from twc_equations import *
from pathlib import Path

E = 2100000
nu = 0.28
ri = 10
ro = 20
pi = 10
po = 1000

PARAMS = np.array([E, nu, ri, ro, pi, po])

p_flags = np.zeros(len(PARAMS))
p_flags[0] = 1

# Nominal evaluation
f0 = radial_displacement(PARAMS)

# Compute true derivative profile
dudE_true = dudE_analytical(PARAMS)

# Use an arbitrary step size and central difference. Let's just focus on elastic modulus
radial_displacement = opti.call_counter(radial_displacement)
radial_displacement.reset_calls()
arbitrary_h = E*0.01*np.ones(len(PARAMS))
arbitrary_deriv = opti.jacobian(radial_displacement, PARAMS, arbitrary_h, f0=f0, perturbation_flags=p_flags, method="central")[0, :]
arbitrary_f_calls = radial_displacement.calls
print(arbitrary_f_calls)

# Compute relative error and error norm
rel_error = np.abs(arbitrary_deriv - dudE_true)/np.abs(dudE_true)
error_norm = np.linalg.norm(rel_error, ord=2)*100
print(error_norm)

file_path = Path("autodx_progress_data.npz")
if not file_path.exists():
    h_opt, deriv = opti.auto_dx(radial_displacement, PARAMS, perturbation_flags=p_flags, verbose=True, progress_data=True)
autodx_data = np.load('autodx_progress_data.npz')
autodx_deriv = autodx_data['deriv'][:, 0, :]
error_norm_autodx = []
for deriv in autodx_deriv:
    rel_error_autodx = np.abs(deriv - dudE_true)/np.abs(dudE_true)
    error_norm_autodx.append(np.linalg.norm(rel_error_autodx, ord=2)*100)

iters = np.arange(len(error_norm_autodx)) + 1
print(iters)

plt.figure(figsize=(3,3), dpi=300)

plt.scatter(arbitrary_f_calls, error_norm, marker='s', color="black", label='h=1% of E')
plt.plot(autodx_data['f_calls'], error_norm_autodx, 'o-', label='AutoDX')

plt.yscale("log")
plt.xlabel("function calls")
plt.ylabel(r"Error norm $|| \mathbf{E} ||_{\mathbf{u_{r}},E}$")
plt.xlim([0, 30])
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()