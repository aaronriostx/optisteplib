###########
OptiStepLib
###########

A simple, standalone Python library incorporating optimal step size selection methods
for finite difference derivative approximations.

HTML Documentation: `OptiStepLib documentation <https://aaronriostx.github.io/optisteplib/>`__

Installation
============

Operating systems
-----------------

Windows
^^^^^^^

For Windows-based systems, it is recommended to install Windows Subsystem for Linux (WSL). `Click here <https://learn.microsoft.com/en-us/windows/wsl/install>`_ for installation steps.
Once WSL is installed, you should be able to launch a Windows terminal and execute basic shell commands i.e. ``ls``, ``mkdir``, ``pwd``, etc.. 
Next you will need to install other command-line utilities like ``wget`` and ``curl``.

.. code-block::

   $ sudo apt update && sudo apt upgrade -y
   $ sudo apt install wget curl -y

Anaconda installation for WSL
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Install the full Anaconda distribution

.. code-block::

   $ curl -O https://repo.anaconda.com/archive/Anaconda3-2025.12-2-Linux-x86_64.sh
   $ bash ~/Anaconda3-2025.12-2-Linux-x86_64.sh

At this point, you will review Anaconda's TOS. Recommended to stick with the default installation options.

.. code-block::
   
   $ source ~/.bashrc
   $ conda --version

Decide whether you would like to activate the ``(base)`` environment when you start up your terminal.

Activated by default.

.. code-block::
   
   $ conda config --set auto_activate_base True

Not activated by default.

.. code-block::
   
   $ conda config --set auto_activate_base False


For more information/troubleshooting tips, visit 
the Linux-based command-line installation `guide <https://www.anaconda.com/docs/getting-started/anaconda/install#not-activated-by-default-2>`_ .

Linux
^^^^^

No other dependencies are required as long as you have access to a basic terminal.

MacOS
^^^^^

No other dependencies are required as long as you have access to a basic terminal.


Anaconda
--------

Ensure that Anaconda distribution is installed on your system. `Click here <https://www.anaconda.com/docs/getting-started/anaconda/install>`_ for installation steps.

Fork the repository
-------------------

You can either clone the repository if you plan to start development. 
See `this guide <https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/fork-a-repo>`_ for more information.
Otherwise, if you do not plan to contribute/develop to OptiStepLib, move onto the next step.

Cloning the repository
----------------------

Cloning from your forked repository (recommended for developers)

.. code-block:: bash

   $ git clone git@github.com:<YOUR-GITHUB-USERNAME>/optisteplib.git

Cloning from the source repository

.. code-block:: bash

   $ git clone git@github.com:<aaronriostx>/optisteplib.git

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
