Uniaxial Compression Abaqus Simulation
======================================

Setting up the function to differentiate
----------------------------------------

This numerical example explores how the optimal step size selection modules interface with an external code, such as Abaqus.
Consider a static analysis of a uniaxial compression modelled as an isotropic, linear elastic material. 
The specimen is a 3D shape with shape parameters length, :math:`L`, width, :math:`W` and height, :math:`H`.
A concentrated load, :math:`P` is applied on the top surface nodes in the -:math:`y` direction, allowing the specimen to compress and expand in the :math:`x` and 
:math:`z` directions due to the Poisson effect.
In this simulation, we are interested in computing the axial stress :math:`\sigma_{22}`. First, we start with setting up an input file that allows
one to substitute parameters. See ``model_template.inp`` Abaqus input file from the ``tests/simple_fea_model/`` directory below:

.. literalinclude:: ../../../tests/simple_fea_model/model_template.inp
    :language: python

Here we can see that the input parameters are wrapped with ``@`` symbols i.e. ``@L@, @W@, @H@``. This is one convenient way to substitute parameter values.
Now, we define a function that passes these parameters in a NumPy array. The function will substitute the parameters, run the Abaqus model and post-process the 
ODB file from a custom Abaqus python script. The function is setup to return a NumPy array for the quantities of interest (QOI).
Here is an example of how a function would be defined to differentiate an Abaqus model.

.. literalinclude:: ../../../tests/simple_fea_model/test_fea_optimal_step_size.py
    :language: python
    :lines: 1-55

Notice that this function calls a post-processing python script ``extract_field_outputs.py``. This is a custom script that opens the ODB and extracts the 
QOI ``S22``. This ``test_model`` function simply takes in a ``np.array()`` that stores all the parameter values.
In addition, optional arguments can be specified when the ``test_model`` function is called.
The input parameters (and optional parameters) are defined. Similar to past numerical examples, an optimal step size selection method is used to
differentiate the function.

.. literalinclude:: ../../../tests/simple_fea_model/test_fea_optimal_step_size.py
    :language: python
    :lines: 58-69

Running the optimal step size routine
-------------------------------------

Before execution, we have to make sure that appropriate dependencies are loaded in.
For example, once we request a compute node on a HPC cluster, we have to load the appropriate modules and activate the Conda environment.

.. code-block:: bash

    $ ml intel/oneapi
    $ ml anaconda3
    $ ml abaqus 
    $ conda activate steppylib-env

Now we can execute the code snippets shown in the previous section. For convenience, we can change directories to ``steppylib/tests/simple_fea_model/`` to run
this example.

.. code-block:: bash
    
    $ cd <path-to-steppylib>/tests/simple_fea_model
    $ python test_fea_optimal_step_size.py

Verification of first-order derivatives
---------------------------------------

After the python script runs to completion, the first-order partial derivative, :math:`\frac{\partial \sigma _{22}}{\partial X_{i}}`, where :math:`X_{i}` is the 
input parameter passed into the ``test_model`` function.

The analytical first-order partial derivatives can be derived by considering the constitutive relation between the axial stress, :math:`\sigma_{22}`, and axial strain, :math:`\varepsilon_{22}`.
A factor of 4 is multiplied the applied load, :math:`P` in this case since a concentrated load of :math:`P` is applied to 4 nodes, see ``nset=TOP-NODES`` in the ``model_template.inp`` file.
The theoretical axial stress we expect is ``-40`` with the corresponding input parameters

.. math::
    \sigma_{22} = E\varepsilon_{22} = \frac{4P}{LW}

The parial derivatives with respect to each input parameter is derived and evaluated using the nominal parameters shown in the ``PARAMS_nominal`` array.

.. math::
    \frac{\partial \sigma _{22}}{\partial L} = -\frac{4P}{L^{2}W} = -(-4000)/((10)^{2}10) = 4

.. math::
    \frac{\partial \sigma _{22}}{\partial W} = -\frac{4P}{LW^{2}} = -(-4000)/((10)^{2}10) = 4

.. math::
    \frac{\partial \sigma _{22}}{\partial H} = 0

.. math::
    \frac{\partial \sigma _{22}}{\partial E} = \varepsilon_{22} = \frac{-40}{210000} = -0.000190476190476

.. math::
    \frac{\partial \sigma _{22}}{\partial \nu} = 0

.. math::
    \frac{\partial \sigma _{22}}{\partial P} = \frac{4}{LW} = 0.004


.. code-block::
    
    Iteration:  1  | Number of function calls: 42  | Global error ratio: [9.28508036e+01 9.28508036e+01 0.00000000e+00 1.11592645e+00 0.00000000e+00 1.06048494e+04]
    | Step size: [ 2.15443469e-01  2.15443469e-01  2.15443469e+00  4.52431285e+04 6.46330407e-02 -2.15443469e+04]
    
    h_opt: [ 2.15443469e-01  2.15443469e-01  2.15443469e+00  4.52431285e+04 6.46330407e-02 -2.15443469e+04]

    derivatives: [[ 4.00094992e+00] [ 4.00094992e+00] [ 0.00000000e+00] [-2.28073443e-08] [ 1.52273804e-02] [ 3.99912512e-02]]