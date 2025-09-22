import subprocess

import h5py as h5
import numpy as np
import steppy as sp

def extract_results(h5_file):
    # Read h5 file
    h5_file = h5.File('my_model_run_sim_1.h5', 'r')
    
    # Extract S22
    return

# Wrap model workflow in python function
def test_model(PARAMS, parameter_labels, model_template_file="model_template.inp", model_output_file="model_run.inp"):
    
    # Define job name
    job_name = f"my_model_run_sim_{sim}"

    # Substitute parameters
    print("Updating parameters...")
    print(f"PARAMS: {PARAMS}")
    sp.substitute_params(model_template_file, model_output_file, parameter_labels, PARAMS)

    # Run abaqus simulation
    print("Running abaqus simulation...")
    subprocess.run(["abaqus", "inp=model_run", f"job={job_name}"])

    # ODB extract from WAVES
    subprocess.run(["odb_extract", f"{job_name}.odb"])

    return 0


# Number of simulations
nsims = 5

# Define paths
model_template_file = "model_template.inp"
model_output_file = "model_output.inp"

# Define parameter labels and values
labels = ["L", "W", "H", "E", "nu", "P"]
PARAMS_nominal= np.array([10, 10, 10, 210000, 0.3, 1000])

# Define step size array
step_sizes = np.array([1e-1, 1e-2, 1e-3, 1e-4, 1e-5])

# Lopp through simulations
for sim in range(nsims):

    # Update parameter array
    PARAMS = PARAMS_nominal + PARAMS_nominal*step_sizes[sim]

    # Call the model
    test_model(PARAMS, labels)