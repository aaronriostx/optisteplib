###########
OptiStepLib
###########

A simple, standalone Python library incorporating optimal step size selection methods
for finite difference derivative approximations.

Installation
============

Operating systems
-----------------

Windows
^^^^^^^

For Windows-based systems, it is recommended to install Windows Subsystem for Linux (WSL). `Click here <https://learn.microsoft.com/en-us/windows/wsl/install>`_ for installation steps.
Once WSL is installed, you should be able to launch a Windows terminal and execute basic shell commands i.e. ``ls``, ``mkdir``, ``pwd``, etc.. 
It is recommended that you use the WSL terminal for the next installation steps.

Linux
^^^^^

No other dependencies are required as long as you have access to a basic terminal.

MacOS
^^^^^

No other dependencies are required as long as you have access to a basic terminal.


Anaconda
--------

Ensure that Anaconda distribution is installed on your system. `Click here <https://www.anaconda.com/docs/getting-started/anaconda/install>`_ for installation steps.


Cloning the repository
----------------------

.. code-block:: bash

   $ git clone git@github.com:aaronriostx/optisteplib.git

Conda environment
-----------------

Set up the dependencies of this repository using the ``environment.yml`` file.

1. Go to root of the cloned repository. Create and activate the conda environment with the supplied ``environment.yml`` file at root:

.. code-block:: bash

   $ cd <path-to-optisteplib>
   $ conda env create -f environment.yml
   $ conda activate optisteplib-env

2. Add ``optisteplib`` to the conda environment

.. code-block:: bash

   $ conda develop .

Local documentation build
=========================

The documentation of the library can be built locally.

1. Ensure that conda environment is activated

.. code-block:: bash

   $ conda activate optisteplib-env

2. Change directory to ``docs`` directory and make a ``build`` directory.

.. code-block:: bash

   $ cd docs
   $ mkdir build

3. Build and open the html documentation (i.e. using Firefox browser)

.. code-block:: bash

   $ sphinx-build -M html source build
   $ cd build/html
   $ firefox index.html