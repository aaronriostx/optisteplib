import numpy as np
import optistep as opti
import matplotlib.pyplot as plt

def ishigami(X, a=7, b=0.05):
    X1, X2, X3 = X
    Y = np.sin(X1) + a*(np.sin(X2))**2 + b*X3**4*np.sin(X1)
    return Y

def ishigami_derivs(X, a=7, b=0.05):
    X1, X2, X3 = X
    dYdX1 = np.cos(X1) + b*X3**4*np.cos(X1)
    dYdX2 = 2*a*np.sin(X2)*np.cos(X2)
    dYdX3 = 4*b*X3**3*np.sin(X1)
    dY = np.array([dYdX1, dYdX2, dYdX3])
    return dY

def relative_error(y, y_hat):
    return np.abs(y-y_hat)/np.abs(y)

# Define evaluation points
X = np.array([1, 0.5, np.pi/2])

# Compute analytical derivatives
deriv_true = ishigami_derivs(X)
print(f"deriv_true: {deriv_true}")

# Use default optistep parameters and compute derivatives
h_opt_CR, deriv_CR = opti.curtis_reid(ishigami, X, progress_data=True)
CR_f_calls = np.load('curtis_reid_progress_data.npz')['f_calls'][-1]

h_opt_GM, deriv_GM = opti.gill_murray(ishigami, X, progress_data=True)
GM_f_calls = np.load('gill_murray_progress_data.npz')['f_calls'][-1]

h_opt_ADX, deriv_ADX = opti.auto_dx(ishigami, X, progress_data=True)
ADX_f_calls = np.load('autodx_progress_data.npz')['f_calls'][-1]

h_opt_proj, deriv_proj = opti.projection_method(ishigami, X, progress_data=True)
PROJ_f_calls = np.load('projection_method_progress_data.npz')['f_calls'][-1]

# Compute relative errors (%)
rel_error_CR = relative_error(deriv_true, deriv_CR[:, 0])*100
rel_error_GM = relative_error(deriv_true, deriv_GM[:, 0])*100
rel_error_ADX = relative_error(deriv_true, deriv_ADX[:, 0])*100
rel_error_proj = relative_error(deriv_true, deriv_proj[:, 0])*100

max_calls = 15
max_iters = 0 

# Use default optistep parameters and compute derivatives
h_opt_CR2, deriv_CR2 = opti.curtis_reid(ishigami, X, max_function_calls=max_calls, verbose=True, progress_data=True)
CR2_f_calls = np.load('curtis_reid_progress_data.npz')['f_calls'][-1]

h_opt_GM2, deriv_GM2 = opti.gill_murray(ishigami, X, max_function_calls=max_calls, verbose=True, progress_data=True)
GM2_f_calls = np.load('gill_murray_progress_data.npz')['f_calls'][-1]

h_opt_ADX2, deriv_ADX2 = opti.auto_dx(ishigami, X, max_function_calls=max_calls, verbose=True, progress_data=True)
ADX2_f_calls = np.load('autodx_progress_data.npz')['f_calls'][-1]

h_opt_proj2, deriv_proj2 = opti.projection_method(ishigami, X, max_function_calls=max_calls, verbose=True, progress_data=True)
PROJ2_f_calls = np.load('projection_method_progress_data.npz')['f_calls'][-1]

# Compute relative errors (%)
rel_error_CR2 = relative_error(deriv_true, deriv_CR2[:, 0])*100
rel_error_GM2 = relative_error(deriv_true, deriv_GM2[:, 0])*100
rel_error_ADX2 = relative_error(deriv_true, deriv_ADX2[:, 0])*100
rel_error_proj2 = relative_error(deriv_true, deriv_proj2[:, 0])*100

# Initialize figure
fig, axes = plt.subplots(1, 2, figsize=(8,3), dpi=300, sharey=False)
axes = axes.flatten()

# Example data
datapoints = ['Curtis-Reid', 'AutoDX', 'Proj. Method']

# Errors for each method at each datapoint
errors = np.array([[rel_error_CR, rel_error_ADX, rel_error_proj],
                   [rel_error_CR2, rel_error_ADX2, rel_error_proj2]])

# Set up bar positions
x = np.arange(len(datapoints))  # positions for D1, D2, D3
width = 0.25  # width of each bar

max_fcn_calls = ['None', f'{max_calls}']

ishigami_calls = np.array([[CR_f_calls, ADX_f_calls, PROJ_f_calls],
                          [CR2_f_calls, ADX2_f_calls, PROJ2_f_calls]])

# Create the grouped bars
for i, ax in enumerate(axes):
    ax.bar(x - width, errors[i][:,0], width, label=r"$\frac{\partial y}{\partial x_{1}}$")
    ax.bar(x,         errors[i][:,1], width, label=r"$\frac{\partial y}{\partial x_{2}}$")
    ax.bar(x + width, errors[i][:,2], width, label=r"$\frac{\partial y}{\partial x_{3}}$")

    # Plot function calls
    ax2 = ax.twinx()
    ax2.plot(ishigami_calls[i, :], 'bo-', label='Function Calls')
    ax2.tick_params(axis='y', labelcolor='blue')

    if i == 1:
        ax2.set_ylabel('Function Calls')
        ax2.set_ylabel('Function Calls', color='blue')
    else:
        ax2.set_yticks([])
    ax2.set_ylim([0, 50])
    ax2.set_yticks(np.arange(0, 51, 5))

    # Add labels and formatting
    if i == 0:
        ax.set_ylabel('Relative error [%]')
    ax.set_title(f'Case {i+1}: Max f. calls: {max_fcn_calls[i]}')
    ax.set_xticks(x)
    ax.set_xticklabels(datapoints)
    ax.set_xticklabels(datapoints, rotation=30, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim([10**(-14), 10**(2)])
    # ax.legend(ncol=3, fontsize=10, loc="upper center")

# Create a single legend below the figure
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.15), fontsize=14)
plt.subplots_adjust(bottom=0.15)

plt.tight_layout()
plt.savefig('ishigami_errors.png', dpi=300, bbox_inches='tight')

# # Perturbation flags study
# ishigami_calls = np.zeros((4, 3))
# methods = [opti.curtis_reid, opti.gill_murray, opti.auto_dx, opti.projection_method]
# labels = ['Curtis-Reid', 'Gill-Murray', 'AutoDX', 'Proj. Method']
# error_markers = ['s', '^', 'x'] # for dy/dx1, dy/dx2, dy/dx3, 
#
# plt.figure(figsize=(5,5), dpi=300)
# for i, method in enumerate(methods):
#
#     # Assign perturbation flags
#     p_flags = np.zeros(3, dtype=int)
#
#     for j in range(1, 3+1):
#
#         p_flags[:j] = 1
#         print(p_flags)
#
#         # Call optistep module
#         h_opt, deriv = method(ishigami, X, perturbation_flags=p_flags, verbose=True)
#
#         # Append f_calls
#         ishigami_calls[i, j-1] = ishigami.calls
#
#     plt.plot(np.arange(3)+1, ishigami_calls[i, :], 'o-', label=labels[i])
#
# print(ishigami_calls)    
#
# plt.legend()
# plt.xlabel('Number of perturbed variables')
# plt.ylabel('Number of function calls')
# plt.xticks(range(1, (3)+1))
# plt.savefig('ishigami_perturbation_flags.png', dpi=300)
