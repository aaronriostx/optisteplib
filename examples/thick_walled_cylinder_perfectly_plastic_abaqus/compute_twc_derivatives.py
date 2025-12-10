import os
import subprocess

import h5py as h5
import matplotlib.pyplot as plt
import numpy as np
import optistep as opti

from datetime import datetime

# Define default parameters (English units (inch))
E = 30*(10**6) # psi
nu = 0.30 # [-]
ri = 1 # in
ro = 2 # in
pi = 36000 # psi
sigma_y = 50000 # psi

# Define labels for parameter substitution
parameter_labels = ["E", "nu", "ri", "ro", "pi", "sigma_y"]

# Define list of pre-processing scripts
preprocessing_scripts = ["twc_perturbed_nodes.py"]

# Define list of input and sub-input files
input_file_list = ["INPUT.inp",
                   "twc-nodes.inp",   
                   "twc-elements.inp",
                   "twc-sets.inp",             
                   "thick_walled_cylinder_section_assignment.inp",
                   "materials.inp",
                   "step.inp",
                   "boundary_conditions.inp",
                   "loads.inp",
                   "output_requests.inp"]

# Define any other dependencies
env_file = "abaqus_v6.env"

# Define post_processing script to extract data
post_processing_script = "extract_odb2npy.py"

# WARN: These are hard-coded and will change depending on global seed size
# Reduced by 1 because of indexing
start_node_ID = 1
end_node_ID = 20161
step_length = 1008
NOI_index = np.arange(start_node_ID, (end_node_ID+step_length), step_length, dtype=int)-1

# Consistent time array
consistent_time_array = np.linspace(0, 1, num=11)

# Wrap the model
def twc_model(PARAMS, parameter_labels=parameter_labels,
              input_file_list=input_file_list, 
              env_file=env_file, post_processing_script=post_processing_script, 
              NOI_index_array=NOI_index, build_directory="build"):

    # Make build directory if it does not exist
    if not os.path.isdir(build_directory):
        os.makedirs(build_directory)

    # Move to build directory
    os.chdir(f"{build_directory}/")

    # Make subdirectory for a specific simulation run
    now = datetime.now()
    timestamp_str = now.strftime("%Y-%m-%d_%H-%M-%S")
    job_name = f"twc_test"
    os.makedirs(f"twc_{timestamp_str}")
    os.chdir(f"twc_{timestamp_str}/")

    # Copy input files to simulation run directory
    for file in input_file_list:
        subprocess.call([f"cp ../../input_files/{file} ./"], shell=True)

    # Copy preprocessing files to build directory
    ri = PARAMS[2]
    ro = PARAMS[3]
    cli_args = [f"--ri {ri} --ro {ro}"]

    for i, file in enumerate(preprocessing_scripts):
        subprocess.call([f"cp ../../part_generators/{file} ./"], shell=True)
        subprocess.run([f"python {file} {cli_args[i]}"], shell=True)

    # Substitute parameters in input files (overwrite the original file in the simulation directory)
    for input_file in input_file_list:
        opti.substitute_params(input_file, input_file, parameter_labels, PARAMS)
    
    # Copy dependencies file
    subprocess.call([f"cp ../../{env_file} ./"], shell=True)

    # Run the simulation
    subprocess.run(["abaqus", "inp=INPUT", f"job={job_name}", "double=both", "output_precision=full", "cpus=4", "interactive"])

    # Copy the post-processing script
    subprocess.call([f"cp ../../{post_processing_script} ./"], shell=True)

    # Extract data to .npz file
    subprocess.run([f"abaqus cae -noGui {post_processing_script} -- --odb_file '{job_name}.odb' --output_npz_filename '{job_name}.npz' "], shell=True)

    # Load the NPZ
    npz_data = np.load(f"{job_name}.npz")

    # Return radial displacement history at node 1 (internal surface) through time
    time = npz_data['time']
    output_data = npz_data['U'][:][:, 0][:, (start_node_ID-1)]

    # Ensure consistent time points by interpolation
    interpolated_output_data = np.interp(consistent_time_array, time, output_data)

    # Plot displacement vs. time response in build directory
    plt.figure(figsize=(4, 4))
    plt.plot(consistent_time_array, interpolated_output_data)
    plt.xlabel('Time [s]')
    plt.ylabel(r'Radial displacement $u_{r}(r=r_{i})$ [in.]')
    plt.tight_layout()
    plt.savefig('radial_displacement_history.png', dpi=300)

    # Print data to console
    print(f'time: {consistent_time_array}')
    print(f'radial displacement: {interpolated_output_data}')

    # Return to parent directory
    os.chdir("../../")

    return interpolated_output_data

# Setup some arguments
max_iters = 100
error_bound = 1e-5
eps = 1e-1
max_gradient_option = True

# Define nominal parameters in array
PARAMS_nominal = np.array([E, nu, ri, ro, pi, sigma_y])

# Compute nominal analysis 
f0 = twc_model(PARAMS_nominal)
print(f'f0: {f0}')

# Pass model into optistep
# p_flags = np.zeros(len(PARAMS_nominal))
# p_flags[-1] = 1 # Only activating sigma_y
# h_opt, deriv = opti.curtis_reid(twc_model, PARAMS_nominal, 
#                               verbose=True, max_iters=max_iters, 
#                               f0=f0, progress_data=True, perturbation_flags=p_flags, optimize_max_gradient=max_gradient_option)
# print(f"Curtis-Reid h_opt: {h_opt}")
# print(f"Curtis-Reid derivatives: {deriv}")
# output_npz_filename = "twc_derivatives_curtis_reid.npz"
# np.savez(output_npz_filename, h_opt=h_opt, derivatives=deriv)

# p_flags = np.zeros(len(PARAMS_nominal))
# p_flags[-1] = 1 # Only activating sigma_y
# h_opt, deriv = opti.gill_murray(twc_model, PARAMS_nominal, 
#                               verbose=True, max_iters=max_iters,
#                               f0=f0, progress_data=True, perturbation_flags=p_flags)
# print(f"Gill-Murray h_opt: {h_opt}")
# print(f"Gill-Murray derivatives: {deriv}")
# output_npz_filename = "twc_derivatives_gill_murray.npz"
# np.savez(output_npz_filename, h_opt=h_opt, derivatives=deriv)

# p_flags = np.zeros(len(PARAMS_nominal))
# p_flags[-1] = 1 # Only activating sigma_y
# h_opt, deriv = opti.auto_dx(twc_model, PARAMS_nominal,
#                           verbose=True, max_iters=max_iters, eps=eps,
#                           f0=f0, progress_data=True, perturbation_flags=p_flags, optimize_max_gradient=max_gradient_option)
# print(f"AutoDX h_opt: {h_opt}")
# print(f"AutoDX derivatives: {deriv}")
# output_npz_filename = "twc_derivatives_auto_dx.npz"
# np.savez(output_npz_filename, h_opt=h_opt, derivatives=deriv)

p_flags = np.zeros(len(PARAMS_nominal))
p_flags[-1] = 1 # Only activating sigma_y
h_opt, deriv = opti.projection_method(twc_model, PARAMS_nominal,
                          verbose=True, max_iters=max_iters, f0=f0,
                          progress_data=True, perturbation_flags=p_flags, optimize_max_gradient=max_gradient_option)
print(f"Proj. Method h_opt: {h_opt}")
print(f"Proj. Method derivatives: {deriv}")
output_npz_filename = "twc_derivatives_projection_method.npz"
np.savez(output_npz_filename, h_opt=h_opt, derivatives=deriv)
