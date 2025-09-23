import os
import subprocess

import h5py as h5
import numpy as np
import steppy as sp

from datetime import datetime

# Wrap model workflow in python function
def test_model(PARAMS, parameter_labels=None, model_template_file="model_template.inp", model_output_file="model_run.inp", build_directory="build"):

    # Make build directory if it does not exist
    if not os.path.isdir(build_directory):
        os.makedirs(build_directory)

    # Move to build directory
    os.chdir(f"{build_directory}/")

    # Make subdirectory for a specific simulation run
    now = datetime.now()
    timestamp_str = now.strftime("%Y-%m-%d_%H-%M-%S")
    job_name = f"sim_test"
    os.makedirs(f"sim_{timestamp_str}")
    os.chdir(f"sim_{timestamp_str}/")

    # Copy template file to simulation run directory
    subprocess.call([f"cp ../../{model_template_file} ./"], shell=True)

    # Substitute parameters
    print("Updating parameters...")
    print(f"PARAMS: {PARAMS}")
    sp.substitute_params(model_template_file, model_output_file, parameter_labels, PARAMS)

    # Run abaqus simulation
    print("Running abaqus simulation...")
    subprocess.run(["abaqus", "inp=model_run", f"job={job_name}", "interactive"])

    # Post-process results from ODB
    print("Running abaqus post-process...")
    abaqus_python_script = "extract_field_outputs.py"
    subprocess.call([f"cp ../../{abaqus_python_script} ."], shell=True)
    subprocess.run([f"abaqus cae -noGui {abaqus_python_script} -- --odb_file '{job_name}.odb' --QOI_index 1 --step_name 'Compression' --output_file '{job_name}.npz' "], shell=True)

    # Load the NPZ
    npz_data = np.load(f"{job_name}.npz")

    # Return the data
    output_data = npz_data['QOI_data']
    print(output_data)

    # Go back to parent directory
    os.chdir("../../")

    return output_data


# Define paths
model_template_file = "model_template.inp"
model_output_file = "model_output.inp"

# Define parameter labels and values
param_labels = ["L", "W", "H", "E", "nu", "P"]
PARAMS_nominal= np.array([10, 10, 10, 210000, 0.3, 1000])

# Call optimal step size method
h_opt, deriv = sp.auto_dx(test_model, PARAMS_nominal, verbose=True, max_function_calls=100, desired_TE_error=1e-5, method="forward", eps=1e-1, parameter_labels=param_labels)
print(f"h_opt: {h_opt}")
print(f"derivatives: {deriv}")
