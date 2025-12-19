import os
import subprocess

import h5py as h5
import numpy as np
import optistep as opti
import matplotlib.pyplot as plt

from datetime import datetime

# Import the twc equations
from examples.analytical_twc.twc_equations import *

# Define the scalar parameters
E = 2100000 # Pa
nu = 0.28 # -
ri = 10 # m
ro = 20 # m
pi = 10 # Pa
po = 1000 # Pa

# Define array for external pressure
po_array = np.array([0, 1, 10, 100, 1000])

# Define the 1d mesh for analytical and FEA
num_nodes = 21
r_points = np.linspace(10, 20, num=num_nodes, endpoint=True)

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

    # Return the radial displacement data. Get the last frame, the radial displacement at the selected nodes
    output_data = npz_data['U'][-1][:, 0][NOI_index_array]

    # Return to parent directory
    os.chdir("../../")

    return output_data

# Loop through pressure loads
for idx, po in enumerate(po_array):

    # Initialize figure
    plt.figure(figsize=(4,4), dpi=300)

    # Define the parameter array
    PARAMS = np.array([E, nu, ri, ro, pi, po])

    # Solve with analytical 
    radial_displacement_analytical = radial_displacement(PARAMS, num_nodes=num_nodes)

    # Solve with Abaqus
    radial_displacement_FEA = twc_model(PARAMS)

    # Plot analytical 
    plt.plot(r_points, radial_displacement_analytical, 'k', alpha=0.3)
    plt.scatter(r_points, radial_displacement_analytical, marker='o', facecolors='none', edgecolors='black', label='Analytical', zorder=2)

    # Plot FEA
    plt.scatter(r_points, radial_displacement_FEA, marker='x', facecolors='red', label='Abaqus', zorder=2)

    # Plot settings
    plt.title(f'Ext. Pressure $P_o$: {po:.1f} Pa')
    plt.legend()
    plt.xlabel('Radial cooordinate, $r$ [m]', fontsize=16)
    plt.ylabel('Radial displacement, $u_{r}(r)$ [m]', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'external_pressure_case_{idx}.png')
    plt.close()

    # Initialize figure 2 
    plt.figure(figsize=(4,4), dpi=300)

    # Compute relative error at each point and plot
    relative_error_profile = np.abs(radial_displacement_analytical - radial_displacement_FEA)/np.abs(radial_displacement_analytical)
    relative_error_profile = 100*relative_error_profile
    plt.plot(r_points, relative_error_profile, 'ro-')

    # Plot settings
    plt.title(f'Ext. Pressure $P_o$: {po:.1f} Pa')
    plt.legend()
    plt.xlabel('Radial cooordinate, $r$ [m]', fontsize=16)
    plt.ylabel('Relative Error [%]', fontsize=16)
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(f'external_pressure_case_{idx}_relative_error.png')
    plt.close()