import os
import subprocess

import h5py as h5
import numpy as np
import optistep as opti

from datetime import datetime

# Define default parameters
E = 2100000
nu = 0.28
pi = 10
po = 1000

# Geometry parameters
ri = 13
ro = 21

# Define labels for parameter substitution
parameter_labels = ["E", "nu", "pi", "po", "ri", "ro"]

# Define list of pre-processing scripts
preprocessing_scripts = ["twc_geometry.py", 
                         "twc_mesh.py"]

# Define list of input and sub-input files
input_file_list = ["INPUT.inp", 
                   "materials.inp",
                   "step.inp",
                   "boundary_conditions.inp",
                   "loads.inp",
                   "output_requests.inp"]

# Define any other dependencies
user_subroutine_file = "umat_le.f90"
env_file = "abaqus_v6.env"

# Define post_processing script to extract data
post_processing_script = "extract_odb2npy.py"

# Define nodes of interest by index (NOI). These are node indices that go from inner to outer radius
NOI_index =[11, 4520, 157, 6290, 156, 6976, 155, 6633, 154, 7418, 153, 6629,
            152, 7993, 151, 7683, 150, 7802, 149, 7435, 10]

# Wrap the model
def twc_model(PARAMS, parameter_labels=parameter_labels,
              input_file_list=input_file_list, user_subroutine_file=user_subroutine_file, 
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

    # Copy preprocessing files to build directory
    ri = PARAMS[4]
    ro = PARAMS[5]
    cli_args = [f"--ri {ri} --ro {ro}", 
                f"--cae_file thick-walled-cylinder.cae"]

    for i, file in enumerate(preprocessing_scripts):
        subprocess.call([f"cp ../../part_generators/{file} ./"], shell=True)
        subprocess.run([f"abaqus cae -noGui {file} -- {cli_args[i]}"], shell=True)

    # Copy input files to simulation run directory
    for file in input_file_list:
        subprocess.call([f"cp ../../input_files/{file} ./"], shell=True)

    # Substitute parameters in input files (overwrite the original file in the simulation directory)
    for input_file in input_file_list:
        opti.substitute_params(input_file, input_file, parameter_labels, PARAMS)
    
    # Copy user-subroutine and environment file
    subprocess.call([f"cp ../../{user_subroutine_file} ./"], shell=True)
    subprocess.call([f"cp ../../{env_file} ./"], shell=True)

    # Run the simulation
    subprocess.run(["abaqus", "inp=INPUT", f"job={job_name}", "double=both", "output_precision=full", f"user={user_subroutine_file}", "cpus=4", "interactive"])

    # # Copy the post-processing script
    # subprocess.call([f"cp ../../{post_processing_script} ./"], shell=True)

    # # Extract data to .npz file
    # print("Running abaqus post-process...")
    # subprocess.run([f"abaqus cae -noGui {post_processing_script} -- --odb_file '{job_name}.odb' --output_npz_filename '{job_name}.npz' "], shell=True)

    # # Load the NPZ
    # npz_data = np.load(f"{job_name}.npz")

    # # Return the radial displacement data. Get the last frame, the radial displacement at the selected nodes
    # output_data = npz_data['U'][-1][:, 0][NOI_index_array]

    # Return to parent directory
    os.chdir("../../")

    return output_data

# Setup some arguments
max_f_calls = 100
error_bound = 1e-5
eps = 1e-1

# Call the optimal step size algorithms and export each result to npz
PARAMS_nominal = np.array([E, nu, pi, po, ri, ro])

twc_model(PARAMS_nominal)

# h_opt, deriv = opti.curtis_reid(twc_model, PARAMS_nominal, 
#                               verbose=True, max_function_calls=max_f_calls, machine_epsilon=error_bound)
# print(f"Curtis-Reid h_opt: {h_opt}")
# print(f"Curtis-Reid derivatives: {deriv}")
# output_npz_filename = "twc_derivatives_curtis_reid.npz"
# np.savez(output_npz_filename, h_opt=h_opt, derivatives=deriv)

# h_opt, deriv = opti.gill_murray(twc_model, PARAMS_nominal, 
#                               verbose=True, max_function_calls=max_f_calls, error_bound=error_bound)
# print(f"Gill-Murray h_opt: {h_opt}")
# print(f"Gill-Murray derivatives: {deriv}")
# output_npz_filename = "twc_derivatives_gill_murray.npz"
# np.savez(output_npz_filename, h_opt=h_opt, derivatives=deriv)

# h_opt, deriv = opti.auto_dx(twc_model, PARAMS_nominal,
#                           verbose=True, max_function_calls=max_f_calls, desired_TE_error=error_bound, eps=eps)
# print(f"AutoDX h_opt: {h_opt}")
# print(f"AutoDX derivatives: {deriv}")
# output_npz_filename = "twc_derivatives_auto_dx.npz"
# np.savez(output_npz_filename, h_opt=h_opt, derivatives=deriv)