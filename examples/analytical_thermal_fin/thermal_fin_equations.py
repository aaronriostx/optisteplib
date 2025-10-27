import numpy as np
import matplotlib.pyplot as plt

# Steady-state solution
def theta_SS(PARAMS):

    # Unpack params
    k, C_p, rho, h_U, Tinf, Tw, b_fin, delta, L, t= PARAMS

    # By default, let x=b (fin tip)
    x = 0
    X = x/b_fin
    
    omega = (2*h_U*b_fin**2)/(k*delta*L)
    SS = np.cosh(omega*X)/np.cosh(omega) 
    return SS

# Transient solution
def theta_tau(PARAMS, j=100):

    # Unpack params
    k, C_p, rho, h_U, Tinf, Tw, b_fin, delta, L, t = PARAMS

    # Number of terms array
    j_array = np.arange(1, j+1)
    
    # By default, let x=b (fin tip)
    x = 0
    X = x/b_fin

    # Parameters
    theta_0 = 0 # Assume T0 = Tinf
    omega = (2*h_U*b_fin**2)/(k*delta*L)
    tau = (t*k)/(b_fin**2) * rho * C_p

    # Initialize
    expression = 0

    for j in j_array:
        lambda_j = np.pi * (2*j - 1)/2
        term_1 = (-1)**(j+1)
        term_2 = (theta_0/lambda_j) - (lambda_j/ (omega**2 + lambda_j**2))
        term_3 = np.cos(lambda_j*X)
        term_4 = np.exp(-(omega**2 + lambda_j**2)*tau)
        expression += (term_1*term_2*term_3*term_4)
    
    TRANSIENT = 2*expression
    return TRANSIENT

def thermal_fin(PARAMS):
    
    # Get the total solution
    SS = theta_SS(PARAMS)
    TRANSIENT = theta_tau(PARAMS)
    TOTAL_SOLUTION = SS + TRANSIENT
    
    return TOTAL_SOLUTION

# Define parameters
k = 7.1 # W/m K
C_p = 580 # J/kg K
rho = 4430 # kg/m3
h_U = 114 # W/m2-K
Tinf = 283 # K
Tw = 389 # K
b_fin = 51*(10**(-3)) # m
delta = 1
L = 1
t = 10 # seconds

time_step = 1 # second
time_array = np.arange(0, t+time_step, time_step)

# Initialize
total_solution = np.zeros(len(time_array))

# Compute temperature at each time step
for idx, t in enumerate(time_array):
    PARAMS = [k, C_p, rho, h_U, Tinf, Tw, b_fin, delta, L, t]
    solution = thermal_fin(PARAMS)
    total_solution[idx] = solution

print(total_solution)
# plt.plot(time_array, total_solution)
# plt.show()