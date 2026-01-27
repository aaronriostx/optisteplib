Fike's Function
===============

Consider the following function

.. math::
    f(x) = \frac{e^{x}}{\sqrt{\sin^{3}(x) + \cos^{3}(x) }}

We will explore step size selection algorithms implemented by ``optistep`` to approximate the first-order finite difference derivative evaluated at :math:`x=1`.

First, let's import the required libraries and define Fike's function and evaluation point.

.. jupyter-execute::

   import numpy as np
   import optistep as opti
   import matplotlib.pyplot as plt
   %matplotlib inline 

   def Fike_func(x):
       return np.exp(x)/np.sqrt(np.sin(x)**3 + np.cos(x)**3)

   x = np.array([1])

Now, we want to call the available optimal step size algorithms and return the optimal step size and derivative. For this example, we will use the Curtis-Reid, Gill-Murray and AutoDX
algorithms. Let's start with the Curtis-Reid method first.

.. jupyter-execute::

   # Call the Curtis-Reid method
   h_opt_CR, fd_CR = opti.curtis_reid(Fike_func, x, verbose=True)
   print(f'Optimal step size: {h_opt_CR}')
   print(f'Finite difference derivative: {fd_CR}')

Let's do the same with the Gill-Murray method,

.. jupyter-execute::

   # Call the Gill-Murray method
   h_opt_GM, fd_GM = opti.gill_murray(Fike_func, x, verbose=True)
   print(f'Optimal step size: {h_opt_GM}')
   print(f'Finite difference derivative: {fd_GM}')   

AutoDX method,

.. jupyter-execute::

   # Call the AutoDX method
   h_opt_ADX, fd_ADX = opti.auto_dx(Fike_func, x, verbose=True)
   print(f'Optimal step size: {h_opt_ADX}')
   print(f'Finite difference derivative: {fd_ADX}')   

and finally the projection method.

.. jupyter-execute::

   # Call the Projection method
   h_opt_PROJ, fd_PROJ = opti.projection_method(Fike_func, x, verbose=True)
   print(f'Optimal step size: {h_opt_PROJ}')
   print(f'Finite difference derivative: {fd_PROJ}')   

Verification of optimal step size selection
-------------------------------------------

Now we want to verify that the optimal step size selection methods did indeed minimize the error. For verification, we need to compute the analytical 
first-order derivative of Fike's function at :math:`x=1`. Let's define the true analytical first-order derivative as a function.

.. jupyter-execute::

   def dFike_dx(x):
       numerator = np.exp(x) * (
            2 * (np.sin(x)**3 + np.cos(x)**3)
            - 3 * (np.sin(x)**2 * np.cos(x) - np.cos(x)**2 * np.sin(x))
        )
       denominator = 2 * (np.sin(x)**3 + np.cos(x)**3)**(3/2)
       return numerator / denominator

Now we define an arbitrary step size selection array, evaluate the first-order forward and central difference derivative and plot the relative error.

.. jupyter-execute::
   
   # Define arbitrary step size array
   step_size_array = np.array([np.logspace(-16, 0, num=200)])

   # Initialize arrays
   forward_fd_array = np.zeros((step_size_array.shape))
   central_fd_array = np.zeros((step_size_array.shape))

   # Compute nominal function evaluation
   f0 = Fike_func(x)

   # Compute finite differences at different step sizes
   for idx, h in enumerate(step_size_array.flatten()):
      h = np.array([h])
      forward_fd_array[0][idx] = opti.jacobian(Fike_func, x, h, f0, method="forward")[0][0]
      central_fd_array[0][idx] = opti.jacobian(Fike_func, x, h, f0, method="central")[0][0]

   # Compute the true derivative for reference
   true_dfdx = dFike_dx(x)

   # Compute the relative errors for each method
   relative_error_forward = np.abs(true_dfdx - forward_fd_array) / np.abs(true_dfdx)
   relative_error_central = np.abs(true_dfdx - central_fd_array) / np.abs(true_dfdx)

   # Initialize figure
   plt.figure(figsize=(5,5), dpi=300)
   props = dict(boxstyle='round', facecolor='white', alpha=0.7)

   # Plot the data
   # plt.loglog(step_size_array[0,:], relative_error_forward[0,:], 'k', label='Forward', alpha=0.3)
   plt.loglog(step_size_array[0,:], relative_error_central[0,:], 'r', label='Central', alpha=0.3)

   a = 10**(-5) 
   b = 1
   plt.axvspan(a, b, color='r', alpha=0.2, lw=0)

   x = 10**(-1)
   y = 10**(-3)
   plt.text(x, y, 'Truncation Error', fontsize=11, bbox=props)

   a = 10**(-5) 
   b = 10**(-15)
   plt.axvspan(a, b, color='b', alpha=0.2, lw=0)

   x = 10**(-6)
   plt.text(x, y, 'Roundoff Error', fontsize=11, bbox=props)

   # Plot settings
   plt.xlabel('Step size, h')
   plt.ylabel('Relative error')
   plt.gca().invert_xaxis()
   plt.xlim([1, 10**(-10)])
   plt.ylim([10**(-15), 1])
   # plt.legend()

   # Show figure
   plt.show()

Now we want to see if the optimal step sizes computed using each different method are minimized. The Curtis-Reid method returns an optimal step size for a central difference and
the Gill-Murray returns one for a forward difference derivative. For this example, AutoDX defaults to a central method. Let's visualize where each of these step sizes land on these curves.

.. jupyter-execute::
   
   # Compute the relative error for each method. given the returned derivatives
   relative_error_CR = np.abs(true_dfdx - fd_CR) / np.abs(true_dfdx)
   relative_error_GM = np.abs(true_dfdx - fd_GM) / np.abs(true_dfdx)
   relative_error_ADX = np.abs(true_dfdx - fd_ADX) / np.abs(true_dfdx)
   relative_error_PROJ = np.abs(true_dfdx - fd_PROJ) / np.abs(true_dfdx)

   # Initialize figure
   plt.figure(figsize=(4,4), dpi=300)

   # Plot the data
   plt.loglog(step_size_array[0,:], relative_error_forward[0,:], 'k', label='Forward', alpha=0.3)
   plt.loglog(step_size_array[0,:], relative_error_central[0,:], 'r', label='Central', alpha=0.3)

   # Plot the errors and the corresponding optimal step sizes
   plt.plot(h_opt_GM, relative_error_GM, 'kx', markersize=8, label='Gill-Murray')
   plt.plot(h_opt_CR, relative_error_CR, 'ro', markersize=8, label='Curtis-Reid')
   plt.plot(h_opt_ADX, relative_error_ADX, 'rx', markersize=8, label='AutoDX')
   plt.plot(h_opt_PROJ, relative_error_PROJ, 'rd', markersize=8, label='Proj. Method')

   # Shaded regions
   props = dict(boxstyle='round', facecolor='white', alpha=0.7)
   a = 10**(-7) 
   b = 1
   plt.axvspan(a, b, color='r', alpha=0.2, lw=0)

   x = 10**(-0.5)
   y = 10**(-6)
   plt.text(x, y, 'Truncation Error', fontsize=11, bbox=props)

   a = 10**(-7) 
   b = 10**(-15)
   plt.axvspan(a, b, color='b', alpha=0.2, lw=0)

   x = 10**(-8.5)
   plt.text(x, y, 'Roundoff Error', fontsize=11, bbox=props)

   # Plot settings
   plt.xlabel('Step size, h')
   plt.ylabel('Relative error')
   plt.gca().invert_xaxis()
   plt.legend(ncols=3, fontsize=7, loc="upper center")
   plt.xlim([1, 10**(-15)])


   # Show figure
   plt.show()