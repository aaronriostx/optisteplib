Usage
=====

OptiStepLib is used solely in Python. It is recommended to utilize NumPy as a minimum for simple examples.

.. jupyter-execute::

    import numpy as np 
    import optistep as opti 

In general, a user will define some function to differentiate. Let's use the following equation as an example:

.. math::
    y = e^{x}\sin(x)

The objective is to estimate the first-order derivative, :math:`\frac{\partial y}{\partial x}` using OptiStepLib.
Let's define this function as ``my_func`` in Python.

.. jupyter-execute::

    def my_func(x):
        y = np.exp(x[0])*np.sin(x[0])
        return y

In general, when a function is defined, the input variable(s) ``x`` is vectorized in order to accomodate multi-variate functions. 
Now, let's use the available OptiStepLib algorithms to estimate :math:`\frac{\partial y}{\partial x}` evaluated at :math:`x=1.`
Currently, there are 4 supported optimal step size algorithms (Curtis-Reid, Gill-Murray, AutoDX, Projection method).

.. jupyter-execute::
    
    x = np.array([1])

    # Return optimal step size and derivative
    h_opt_CR, deriv_CR = opti.curtis_reid(my_func, x)
    h_opt_GM, deriv_GM = opti.gill_murray(my_func, x)
    h_opt_ADX, deriv_ADX = opti.auto_dx(my_func, x)
    h_opt_PROJ, deriv_PROJ = opti.projection_method(my_func, x)

    # Print information to console
    print("----------------------------------------------------")
    print("|  Algorithm  |     h_opt        |       dy/dx     |")
    print("----------------------------------------------------")
    print(f"|Curtis-Reid  | {h_opt_CR} | {deriv_CR}  |")
    print(f"|Gill-Murray  | {h_opt_GM} | {deriv_GM}  |")
    print(f"|AutoDX       | {h_opt_ADX} | {deriv_ADX}  |")
    print(f"|Proj. Method | {h_opt_PROJ} | {deriv_PROJ}  |")

By default, optimal step size and derivatives are returned as NumPy formatted arrays, again to accomodate
multi-variate and multi-valued functions. There are additional features that we can pass into these modules.
Let's say that we want to see the progression of the algorithms. We can set ``verbose=True``.

.. jupyter-execute::

    # Return optimal step size and derivative, calling the verbose option
    h_opt_CR, deriv_CR = opti.curtis_reid(my_func, x, verbose=True)
    h_opt_GM, deriv_GM = opti.gill_murray(my_func, x, verbose=True)
    h_opt_ADX, deriv_ADX = opti.auto_dx(my_func, x, verbose=True)
    h_opt_PROJ, deriv_PROJ = opti.projection_method(my_func, x, verbose=True)

The keyword arguments for each module are unique and not all have the same supported keyword arguments. Please see
the optimal step size tools API, :ref:`optimal-step-size-selection-tools`.