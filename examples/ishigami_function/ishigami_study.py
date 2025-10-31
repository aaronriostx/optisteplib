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
h_opt_CR, deriv_CR = opti.curtis_reid(ishigami, X, verbose=True)
h_opt_GM, deriv_GM = opti.gill_murray(ishigami, X, verbose=True)
h_opt_ADX, deriv_ADX = opti.auto_dx(ishigami, X, verbose=True)
h_opt_proj, deriv_proj = opti.projection_method(ishigami, X, verbose=True)

# Compute relative errors (%)
rel_error_CR = relative_error(deriv_true, deriv_CR[:, 0])*100
rel_error_GM = relative_error(deriv_true, deriv_GM[:, 0])*100
rel_error_ADX = relative_error(deriv_true, deriv_ADX[:, 0])*100
rel_error_proj = relative_error(deriv_true, deriv_proj[:, 0])*100

# Use default optistep parameters and compute derivatives
h_opt_CR2, deriv_CR2 = opti.curtis_reid(ishigami, X, max_function_calls=10, verbose=True)
h_opt_GM2, deriv_GM2 = opti.gill_murray(ishigami, X, max_function_calls=10, verbose=True)
h_opt_ADX2, deriv_ADX2 = opti.auto_dx(ishigami, X, max_function_calls=10, verbose=True)
h_opt_proj2, deriv_proj2 = opti.projection_method(ishigami, X, max_function_calls=10, verbose=True)

# Compute relative errors (%)
rel_error_CR2 = relative_error(deriv_true, deriv_CR2[:, 0])*100
rel_error_GM2 = relative_error(deriv_true, deriv_GM2[:, 0])*100
rel_error_ADX2 = relative_error(deriv_true, deriv_ADX2[:, 0])*100
rel_error_proj2 = relative_error(deriv_true, deriv_proj2[:, 0])*100

# Initialize figure
fig, axes = plt.subplots(1, 2, figsize=(8,3), dpi=300, sharey=True)
axes = axes.flatten()

# Example data
datapoints = ['Curtis-Reid', 'Gill-Murray', 'AutoDX', 'Proj. Method']

# Errors for each method at each datapoint
errors = np.array([[rel_error_CR, rel_error_GM, rel_error_ADX, rel_error_proj],
                   [rel_error_CR2, rel_error_GM2, rel_error_ADX2, rel_error_proj2]])

# Set up bar positions
x = np.arange(len(datapoints))  # positions for D1, D2, D3
width = 0.25  # width of each bar

max_fcn_calls = [100, 10]

# Create the grouped bars
for i, ax in enumerate(axes):
    ax.bar(x - width, errors[i][:,0], width, label=r"$\frac{\partial y}{\partial x_{1}}$")
    ax.bar(x,         errors[i][:,1], width, label=r"$\frac{\partial y}{\partial x_{2}}$")
    ax.bar(x + width, errors[i][:,2], width, label=r"$\frac{\partial y}{\partial x_{3}}$")

    # Add labels and formatting
    if i == 0:
        ax.set_ylabel('Relative error [%]')
    ax.set_title(f'Case {i+1}: Max function calls: {max_fcn_calls[i]}')
    ax.set_xticks(x)
    ax.set_xticklabels(datapoints)
    ax.set_xticklabels(datapoints, rotation=45, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim([10**(-14), 10**(0)])
    ax.legend(ncol=3, fontsize=10, loc="upper center")

plt.tight_layout()
plt.savefig('ishigami_errors.png', dpi=300)