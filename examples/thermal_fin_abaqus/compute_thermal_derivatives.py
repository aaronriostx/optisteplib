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

# Define list of pre-processing scripts
preprocessing_scripts = ["fin_perturbed_nodes.py"]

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

    # Copy preprocessing files to build directory
    b_fin = PARAMS[6]
    cli_args = [f"--b_fin {b_fin}"]

    for i, file in enumerate(preprocessing_scripts):
        subprocess.call([f"cp ../../part_generators/{file} ./"], shell=True)
        subprocess.run([f"python {file} {cli_args[i]}"], shell=True)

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

    # Lets nondimensionalize it
    Tinf = PARAMS_nominal[4]
    Tw = PARAMS_nominal[5]
    theta = (output_data-Tinf)/(Tw-Tinf)

    # Return to parent directory
    os.chdir("../../")

    return theta

# Run optimal step size routines
PARAMS_nominal = np.array([k, C_p, rho, h_U, Tinf, Tw, b_fin])
parameter_labels = ["k", "C_p", "rho", "h_U", "Tinf", "Tw", "b_fin"]
error_bound = 1e-5
max_f_calls = 1000
eps = 1e-1

perturbation_flags = np.zeros(len(PARAMS_nominal))
perturbation_flags[0] = 1 # k
perturbation_flags[0] = 4 # Tinf

h_opt, deriv = opti.curtis_reid(thermal_fin_model, PARAMS_nominal, 
                              verbose=True, max_function_calls=max_f_calls, machine_epsilon=error_bound, perturbation_flags=perturbation_flags,
                              parameter_labels=parameter_labels)
print(f"Curtis-Reid h_opt: {h_opt}")
print(f"Curtis-Reid derivatives: {deriv}")
output_npz_filename = "thermal_fin_derivatives_curtis_reid.npz"
np.savez(output_npz_filename, h_opt=h_opt, derivatives=deriv)

h_opt, deriv = opti.auto_dx(thermal_fin_model, PARAMS_nominal,
                          verbose=True, max_function_calls=max_f_calls, desired_TE_error=error_bound, eps=eps, perturbation_flags=perturbation_flags,
                          parameter_labels=parameter_labels)
print(f"AutoDX h_opt: {h_opt}")
print(f"AutoDX derivatives: {deriv}")
output_npz_filename = "thermal_fin_derivatives_auto_dx.npz"
np.savez(output_npz_filename, h_opt=h_opt, derivatives=deriv)

h_opt, deriv = opti.projection_method(thermal_fin_model, PARAMS_nominal,
                          verbose=True, max_function_calls=max_f_calls, perturbation_flags=perturbation_flags,
                          parameter_labels=parameter_labels)
print(f"Proj. Method h_opt: {h_opt}")
print(f"Proj. Method derivatives: {deriv}")
output_npz_filename = "thermal_fin_derivatives_projection_method.npz"
np.savez(output_npz_filename, h_opt=h_opt, derivatives=deriv)

h_opt, deriv = opti.gill_murray(thermal_fin_model, PARAMS_nominal, 
                        verbose=True, max_function_calls=max_f_calls, perturbation_flags=perturbation_flags,
                        parameter_labels=parameter_labels)
print(f"Gill-Murray h_opt: {h_opt}")
print(f"Gill-Murray derivatives: {deriv}")
output_npz_filename = "thermal_fin_derivatives_gill_murray.npz"
np.savez(output_npz_filename, h_opt=h_opt, derivatives=deriv)