Thick-walled Cylinder Abaqus Simulation
=======================================

Setting up the python function to differentiate
-----------------------------------------------

The thick-walled cylinder problem shown in :ref:`analytical-thick-walled-cylinder` is modelled in 
finite element software, Abaqus/Standard 2024. The simulation requires a series of Abaqus input files,
a user subroutine and an Abaqus environment file. A post-processing Abaqus python script is used to extract
the radial displacement along a line going from the inner to outer radius.

In this case, we want to define a simple workflow that updates the input parameters to the input files, runs
the simulation and extracts and returns the radial displacements in a NumPy array.

A code snippet is shown below of the main Python function that will be differentiated.

.. literalinclude:: ../../../examples/thick_walled_cylinder_abaqus/compute_twc_derivatives.py
    :language: python
    :lines: 50-107

The ``twc_model()`` function has a required parameter, ``PARAMS``, that define all of the input parameters that
are substituted in Abaqus input files. The other positional arguments are defined to copy dependencies to the 
simulation run directory. The function will create a designated simulation run directory, copy all the necessary
files, run the simulation, post-process the output database (ODB) file and return radial displacements for a given set of nodes
of interest (NOI). For instance, the arguments to ``twc_model()`` should look something like this.

.. literalinclude:: ../../../examples/thick_walled_cylinder_abaqus/compute_twc_derivatives.py
    :language: python
    :lines: 10-40

Now, we can simply call an optimal step size selection routine and extract the optimal step sizes for each perturbed parameter and the corresponding
first-order partial derivatives of radial displacement with respect to each perturbed parameter. For example, we can call the Curtis-Reid, Gill-Murray and 
AutoDX algorithms to determine optimal step sizes and return the accurate finite difference derivatives. See below for Curtis-Reid:

.. literalinclude:: ../../../examples/thick_walled_cylinder_abaqus/compute_twc_derivatives.py
    :language: python
    :lines: 114-122

Running the SLURM workflow
--------------------------
.. attention:: The following workflow requires access to Abaqus and is recommended to be executed on a high-performance computing cluster (HPC).
    For UTSA researchers, use `ARC <https://www.utsa.edu/techsolutions/ResearchSupport/hpc.html>`_. The following instructions are tailored for ARC.

After logging into the HPC (ARC in this case), we need to locate and run the SLURM batch script, ``compute_twc_derivs_slurm.job``.

.. code-block:: bash

    $ cd <path-to-optisteplib>/examples/thick_walled_cylinder_abaqus/
    $ sbatch compute_twc_derivs_slurm.job

The execution will take a few minutes since each simulation is ran indepedently. In the end, three NumPy files will be generated and will be used for post-processing:

* ``twc_derivatives_curtis_reid.npz``
* ``twc_derivatives_gill_murray.npz``
* ``twc_derivatives_auto_dx.npz``

In the latest execution, the SLURM job takes ~45 minutes to find the optimal step size for the elastic modulus, Poisson's ratio and the applied pressure loads. 
The derivative profiles are automatically generated that compares the optimal step size selection algorithms. The image file ``twc_derivative_profiles.png`` is generated
and shows the partial derivative of radial displacements with respect to each perturbed parameter.

The derivatives of radial displacements with respect to the input parameters defined in ``PARAMS``
is shown below. The black line are the analytical derivatives and the points are obtained by performing
finite difference differentiation on the Abaqus finite element model. The optimal step size for each
derivative profile was determined applying ``optistep`` as shown in the previous code snippets.

.. figure:: ../_static/twc_derivative_profiles.png
   :scale: 20 %
   :alt: twc-derivative-profiles-abaqus

   Verification of derivative profiles of radial displacement with respect to model parameters.
   Black line are analytical derivatives and points are obtained by using ``optistep`` for the
   finite element model.

.. figure:: ../_static/twc_derivative_errors.png
   :scale: 20 %
   :alt: twc-derivative-errors-abaqus

   L2 error norms of each derivative profile against analytical results. All error norms below 1% error