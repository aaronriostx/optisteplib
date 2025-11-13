import os
import subprocess

import h5py as h5
import numpy as np
import optistep as opti

from examples.analytical_twc.twc_equations import *

from datetime import datetime

# Define default parameters
E = 2100000
nu = 0.28
ri = 10
ro = 20
pi = 10
po = 1000

# Define labels for parameter substitution
parameter_labels = ["E", "nu", "ri", "ro", "pi", "po"]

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

# Define the model workflow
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

    # Return the radial displacement data. Get the last frame, the radial displacement at the selected nodes
    output_data = npz_data['U'][-1][:, 0][NOI_index_array]

    # Return to parent directory
    os.chdir("../../")

    return output_data

# Create a function to track the error convergence
def generate_error_norm_array(npz_filename, module, X,  reference_array, parameter_index=0, f0=None, h_array=None):

    p_flags = np.zeros(len(X))
    p_flags[0] = 1

    # Dirty method but oh well
    if module == opti.curtis_reid:
        h_opt, deriv = module(twc_model,
                                X, perturbation_flags=p_flags,
                                verbose=True, machine_epsilon=error_bound, progress_data=True,
                                progress_filename=npz_filename, f0=f0)
    elif module == opti.auto_dx:
        h_opt, deriv = module(twc_model,
                                X, perturbation_flags=p_flags,
                                verbose=True, desired_TE_error=error_bound, progress_data=True,
                                progress_filename=npz_filename, f0=f0)
    elif module == opti.jacobian:

        # Check existence of h_array
        if h_array is None:
            raise ValueError('No step size applied.')
        
        # Compute derivatives with arbitrary step size
        deriv = module(twc_model, X, h_array, f0=f0, perturbation_flags=p_flags)

        # Compute relative error and error norm and return
        error_norm = []
        rel_error = np.abs(deriv - reference_array)/np.abs(reference_array)
        error_norm.append(np.linalg.norm(rel_error, ord=2)*100)
        return error_norm
    else:
        h_opt, deriv = module(twc_model,
                                X, perturbation_flags=p_flags,
                                verbose=True, progress_data=True,
                                progress_filename=npz_filename, f0=f0)  
        
    
    data = np.load(npz_filename)
    deriv_history = data['deriv'][:, parameter_index, :]
    print(deriv_history[0])
    f_call_history = data['f_calls']
    h_history = data['h'][::6] # temporary fix, getting every 6th value, need to reformat in implementation
    h_history = np.array(h_history)
    print(h_history)

    # Replace last step size with returned optimal step size. temporary fix 
    h_history[-1] = h_opt[0]
    h_history = np.delete(h_history, 0)

    # Format the step size into a relative step size of E 
    h_history = (1/X[0])*h_history

    print(h_history)
    error_norm = []

    for deriv in deriv_history:
        rel_error = np.abs(deriv - reference_array)/np.abs(reference_array)
        error_norm.append(np.linalg.norm(rel_error, ord=2)*100)

    return error_norm

# Define nominal parameters in array
PARAMS_nominal = np.array([E, nu, ri, ro, pi, po])

# R domain for analytical and FEA
r_points_analytical = np.linspace(10, 20, num=20, endpoint=True)
r_points = np.linspace(10, 20, num=21, endpoint=True)

# Compute true derivative wrt E profile
dudE_true = dudE_analytical(PARAMS_nominal)
dudE_true_interp = np.interp(r_points, r_points_analytical, dudE_true)


# Setting up OptiStep Runs

# Setup some arguments
max_iters = 100
error_bound = 1e-5
eps = 1e-1

# Compute nominal analysis 
f0 = twc_model(PARAMS_nominal)

# Define the perturbation flags, just looking at E
p_flags = np.zeros(len(PARAMS_nominal))
p_flags[0] = 1

# # Curtis-Reid
# npz_filename = "curtis_reid_progress_data.npz"
# module = opti.curtis_reid
# f_calls_curtis_reid, error_norm_curtis_reid, h_curtis_reid = generate_error_norm_array(npz_filename, module, PARAMS_nominal, 
#                                                                                        reference_array=dudE_true_interp, f0=f0)

# # Gill-Murray
# npz_filename = "gill_murray_progress_data.npz"
# module = opti.gill_murray
# f_calls_gill_murray, error_norm_gill_murray, h_gill_murray = generate_error_norm_array(npz_filename, module, PARAMS_nominal, 
#                                                                                        reference_array=dudE_true_interp, f0=f0)

# # AutoDX (Central)
# npz_filename = "autodx_progress_data.npz"
# module = opti.auto_dx
# f_calls_autodx, error_norm_autodx, h_auto_dx = generate_error_norm_array(npz_filename, module, PARAMS_nominal, 
#                                                                          reference_array=dudE_true_interp, f0=f0)

# # Projection Method (Central)
# npz_filename = "projection_method_progress_data.npz"
# module = opti.projection_method
# f_calls_projection_method, error_norm_projection_method, h_projection_method = generate_error_norm_array(npz_filename, module, PARAMS_nominal, 
#                                                                                                          reference_array=dudE_true_interp, f0=f0)

# # Export data to .npz file
# error_data_filename = "curtis_reid_error_history.npz"
# np.savez(error_data_filename, f_calls=f_calls_curtis_reid, error_norms=error_norm_curtis_reid, h=h_curtis_reid)

# error_data_filename = "gill_murray_error_history.npz"
# np.savez(error_data_filename, f_calls=f_calls_gill_murray, error_norms=error_norm_gill_murray, h=h_gill_murray)

# error_data_filename = "auto_dx_error_history.npz"
# np.savez(error_data_filename, f_calls=f_calls_autodx, error_norms=error_norm_autodx, h=h_auto_dx)

# error_data_filename = "projection_method_error_history.npz"
# np.savez(error_data_filename, f_calls=f_calls_projection_method, error_norms=error_norm_projection_method, h=h_projection_method)

# Apply arbitrary step sizes and compute derivatives
percent = [0.1, 0.01, 0.001]

npz_filename = "10_percent_progress_data.npz"
module = opti.jacobian
arbitrary_h = E*percent[0]*np.ones(len(PARAMS_nominal))
error_norm_10_percent = generate_error_norm_array(npz_filename, module, PARAMS_nominal, 
                                                  reference_array=dudE_true_interp, f0=f0, h_array=arbitrary_h)
np.savez(npz_filename, error_norms=error_norm_10_percent)

npz_filename = "1_percent_progress_data.npz"
module = opti.jacobian
arbitrary_h = E*percent[1]*np.ones(len(PARAMS_nominal))
error_norm_1_percent = generate_error_norm_array(npz_filename, module, PARAMS_nominal, 
                                                  reference_array=dudE_true_interp, f0=f0, h_array=arbitrary_h)
np.savez(npz_filename, error_norms=error_norm_1_percent)

npz_filename = "point_1_percent_progress_data.npz"
module = opti.jacobian
arbitrary_h = E*percent[2]*np.ones(len(PARAMS_nominal))
error_norm_point_1_percent = generate_error_norm_array(npz_filename, module, PARAMS_nominal, 
                                                  reference_array=dudE_true_interp, f0=f0, h_array=arbitrary_h)
np.savez(npz_filename, error_norms=error_norm_point_1_percent)
