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
    :lines: 44-94

The ``twc_model()`` function has a required parameter, ``PARAMS``, that define all of the input parameters that
are substituted in Abaqus input files. The other positional arguments are defined to copy dependencies to the 
simulation run directory. For instance, the arguments to ``twc_model()`` should look something like this.

.. literalinclude:: ../../../examples/thick_walled_cylinder_abaqus/compute_twc_derivatives.py
    :language: python
    :lines: 10-35
