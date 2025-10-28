import numpy as np
import matplotlib.pyplot as plt

# Steady-state solution
def theta_SS(PARAMS):

    # Unpack params
    k, C_p, rho, h_U, Tinf, Tw, b_fin, delta, L, t = PARAMS

    # By default, let x=0 (fin tip)
    x = 0
    X = x/b_fin
    
    omega = (2*h_U*(b_fin)**2)/(k*delta*L)
    SS = np.cosh(np.sqrt(omega)*X)/np.cosh(np.sqrt(omega)) 
    return SS

# Transient solution
def theta_tau(PARAMS, j_terms=100):

    # Unpack params
    k, C_p, rho, h_U, Tinf, Tw, b_fin, delta, L, t = PARAMS

    # Number of terms array
    j_array = np.arange(1, j_terms+1)
    
    # By default, let x=0 (fin tip)
    x = 0
    X = x/b_fin

    # Parameters
    theta_0 = 0 # Assume T0 = Tinf
    omega = (2*h_U*(b_fin)**2)/(k*delta*L)
    alpha = k/(rho * C_p)
    tau = (alpha*t)/((b_fin)**2)

    # Initialize
    expression = 0

    for j in j_array:
        lambda_j = np.pi * ((2*j - 1)/2)
        term_1 = (-1)**(j+1)
        term_2 = (theta_0/lambda_j) - (lambda_j/ (omega + (lambda_j)**2))
        term_3 = np.cos(lambda_j*X)
        term_4 = np.exp(-(omega + (lambda_j)**2)*tau)
        expression += (term_1*term_2*term_3*term_4)
    
    TRANSIENT = 2*expression
    return TRANSIENT

def thermal_fin(PARAMS, time_step=1):

    # Unpack params
    k, C_p, rho, h_U, Tinf, Tw, b_fin, delta, L, t = PARAMS
    
    # Define the time array
    time_array = np.arange(0, t+time_step, time_step)

    # Initialize
    total_solution = np.zeros(len(time_array))

    # Compute temperature at each time step
    for idx, t in enumerate(time_array):
        PARAMS = [k, C_p, rho, h_U, Tinf, Tw, b_fin, delta, L, t]
        SS = theta_SS(PARAMS)
        TRANSIENT = theta_tau(PARAMS)
        total_solution[idx] = SS + TRANSIENT
    
    # Replace first entry with initial condition
    total_solution[0] = 0 # (T0 = Tinf)
    
    return time_array, total_solution

# Define parameters
k = 7.1 # W/m K
C_p = 580 # J/kg K
rho = 4430 # kg/m3
h_U = 114 # W/m2-K
Tinf = 283 # K
Tw = 389 # K
b_fin = 51*(10**(-3)) # m
delta = 4.75*(10**(-3)) # m
L = 1 # m
t = 450 # seconds

# Assemble the input parameter array and solve
PARAMS = [k, C_p, rho, h_U, Tinf, Tw, b_fin, delta, L, t]
time_array, total_solution = thermal_fin(PARAMS)

temperature_solution = total_solution*(Tw - Tinf) + Tinf

plt.figure(figsize=(5, 5), dpi=100)
plt.plot(time_array, total_solution)
plt.xlabel('Time [s]')
plt.ylabel(r'$\theta=\frac{T - T_{\infty}}{T_{W} - T_{\infty}}$')
plt.tight_layout()
plt.show()

plt.figure(figsize=(5, 5), dpi=100)
plt.plot(time_array, temperature_solution)
plt.xlabel('Time [s]')
plt.ylabel(r'$T$ at fin tip')
plt.tight_layout()
plt.show()