import numpy as np
import optistep as opti 
import matplotlib.pyplot as plt

from twc_equations import *
from pathlib import Path

def generate_error_norm_array(npz_filename, module, reference_array, parameter_index=0):

    file_path = Path(npz_filename)
    if not file_path.exists():
        h_opt, deriv = module(radial_displacement, PARAMS, perturbation_flags=p_flags, verbose=True, progress_data=True, max_function_calls=1000, progress_filename=npz_filename)
    data = np.load(npz_filename)
    deriv_history = data['deriv'][:, parameter_index, :]
    f_call_history = data['f_calls']
    error_norm = []
    for deriv in deriv_history:
        rel_error = np.abs(deriv - reference_array)/np.abs(reference_array)
        error_norm.append(np.linalg.norm(rel_error, ord=2)*100)

    return f_call_history, error_norm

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

# Curtis-Reid
npz_filename = "curtis_reid_progress_data.npz"
module = opti.auto_dx
f_calls_curtis_reid, error_norm_curtis_reid = generate_error_norm_array(npz_filename, module, reference_array=dudE_true)

# AutoDX
npz_filename = "autodx_progress_data.npz"
module = opti.auto_dx
f_calls_autodx, error_norm_autodx = generate_error_norm_array(npz_filename, module, reference_array=dudE_true)


plt.figure(figsize=(3,3), dpi=300)

plt.scatter(arbitrary_f_calls, error_norm, marker='s', color="black", label='h=1% of E')
plt.plot(f_calls_autodx, error_norm_autodx, 'o-', label='AutoDX')

plt.yscale("log")
plt.xlabel("Function calls")
plt.ylabel(r"Error norm $|| \mathbf{E} ||_{\mathbf{u_{r}},E}$ [%]")
plt.xlim([0, 30])
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()