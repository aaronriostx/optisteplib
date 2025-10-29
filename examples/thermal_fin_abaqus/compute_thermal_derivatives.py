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

# Secondary parameters
Qv = 735 # W/m3-K
q_surface = Qv*(Tw - Tinf)*delta # W/m2 ~ (338.909)

# Define parameter labels
parameter_labels = ["k", "C_p", "rho", "h_U", "Tinf", "Tw", "b_fin", "delta", "L"]

# Define list of input and sub-input files
input_file_list = ["INPUT.inp",
                   "fin-nodes.inp",   
                   "fin-elements.inp",
                   "fin-sets.inp",             
                   "fin-section-assignment.inp",
                   "materials.inp",
                   "predefined-fields.inp",
                   "step.inp",
                   "boundary-conditions.inp",
                   "loads.inp",
                   "interactions.inp",
                   "output-requests.inp"]

# Define post_processing script to extract data
post_processing_script = "extract_temperature_history_from_odb.py"

# Wrap the model
def thermal_fin_model(PARAMS, parameter_labels=parameter_labels,
                      input_file_list=input_file_list, 
                      build_directory="build", job_name="thermal_fin"):

    # Make build directory if it does not exist
    if not os.path.isdir(build_directory):
        os.makedirs(build_directory)

    # Move to build directory
    os.chdir(f"{build_directory}/")

    # Make subdirectory for a specific simulation run
    now = datetime.now()
    timestamp_str = now.strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs(f"thermal_fin_{timestamp_str}")
    os.chdir(f"thermal_fin_{timestamp_str}/")

    # Copy input files to simulation run directory
    for file in input_file_list:
        subprocess.call([f"cp ../../input_files/{file} ./"], shell=True)

    # Substitute parameters in input files (overwrite the original file in the simulation directory)
    for input_file in input_file_list:
        opti.substitute_params(input_file, input_file, parameter_labels, PARAMS)

    # Run the simulation
    subprocess.run(["abaqus", "inp=INPUT", f"job={job_name}", "double=both", "output_precision=full", "cpus=4", "interactive"])

    # Copy the post-processing script
    subprocess.call([f"cp ../../{post_processing_script} ./"], shell=True)

    # Extract data to .npz file
    subprocess.run([f"abaqus cae -noGui {post_processing_script} -- --odb_file '{job_name}.odb' --output_npz_filename '{job_name}.npz' "], shell=True)

    # Load the NPZ
    npz_data = np.load(f"{job_name}.npz")

    # Return the temperature history from the fin node
    output_data = npz_data['NT11']
    print(output_data)

    # Return to parent directory
    os.chdir("../../")

    return output_data

# TEST RUN
PARAMS_nominal = np.array([k, C_p, rho, h_U, Tinf, Tw])
parameter_labels = ["k", "C_p", "rho", "h_U", "Tinf", "Tw"]
thermal_fin_model(PARAMS_nominal, parameter_labels=parameter_labels)