import numpy as np 
import optistep as opti 

# Define a step size array 
step_size_array = np.logspace(1, -12, num=20)

# Define the model (temporary for testing)

def my_model(X):
    return np.sin(X**2) + np.cos(X**2)

X = np.array([1])

# Setup max iters for autodx, pass in initial step size
for h in step_size_array:

    # TODO: Allow optistep modules to take in a user-defined step size as the initial step size.
    # Call the autodx functio_
    opti.auto_dx(my_model, X, progress_data=True, max_iters=1)

    # Extract the truncation error
    data = np.load('autodx_progress_data.npz')
    TE = data['TE'][-1, 0] # Last row, first column
    print(TE)
