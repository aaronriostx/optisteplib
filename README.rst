.. image:: https://raw.githubusercontent.com/aaronriostx/steppylib/tree/3-update-readme-and-docs-with-working-logo/docs/source/images/StepPyLib-1000x300.png
   :height: 200 px
   :width: 200 px
   :align: center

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

*************************
Local documentation build
*************************

The documentation of the library can be built locally.

1. Ensure that conda environment is activated

.. code-block:: bash

   $ conda activate steppylib-env

2. Change directory to ``docs`` directory and make a ``build`` directory.

.. code-block:: bash

   $ cd docs
   $ mkdir build

3. Build and open the html documentation (i.e. using Firefox browser)

.. code-block:: bash

   $ sphinx-build -M html source build
   $ cd build/html
   $ firefox index.html

**********
Contact Us
**********

- `G. Aaron Rios <gaaronrios@gmail.com>`_