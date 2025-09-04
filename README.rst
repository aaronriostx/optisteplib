#########
StepPyLib
#########

A simple, standalone Python library incorporating optimal step size selection methods
for finite difference derivative approximations.

************
Installation
************ 

Anaconda
========

Ensure that Anaconda distribution is installed on your system. `Click here <https://www.anaconda.com/docs/getting-started/anaconda/install>`_ for installation steps

Cloning the repository
======================

.. code-block:: bash

   $ git clone git@github.com:aaronriostx/steppylib.git

Conda environment
=================

Set up the dependencies of this repository using the ``environment.yml`` file.

1. Go to root of the cloned repository. Create and activate the conda environment with the supplied ``environment.yml`` file at root:

.. code-block:: bash

   $ cd <path-to-steppylib>
   $ conda env create -f environment.yml
   $ conda activate steppylib-env

2. Add ``steppylib`` to the conda environment

.. code-block:: bash

   $ conda develop .
