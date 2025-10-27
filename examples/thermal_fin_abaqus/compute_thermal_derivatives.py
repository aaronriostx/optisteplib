import os
import subprocess

import h5py as h5
import numpy as np
import optistep as opti

from datetime import datetime

# Define model parameters
k = 7.1 # W/m K
C_p = 580 # J/kg K
rho = 4430 # kg/m3
h_U = 114 # W/m2-K
Tinf = 283 # K
Tw = 389 # K
b_fin = 51*(10**(-3)) # m
delta = 4.75*(10**(-3)) # m
L = 1 # m
t = 450 # seconds (omitted since we will not perturb this parameter)

# Define parameter labels
parameter_labels = ["k", "C_p", "rho", "h_U", "Tinf", "Tw", "b_fin", "delta", "L"]