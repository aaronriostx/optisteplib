Analytical Thick-walled Cylinder
================================

Consider a simple thick-walled cylinder under internal and external pressure loads.

.. figure:: ../_static/twc-quarter-symm.png
   :scale: 50 %
   :alt: twc-quarter-symm

   Thick-walled cylinder model under internal and external pressure loads.

The cylinder is made up of a isotropic, linear elastic material with Elastic modulus, :math:`E` and Poisson's ratio, :math:`\nu`.
The radial displacement, :math:`u_{r}`, can be calculated analytically

.. math::
    u_{r}(r) = \frac{r(1+\nu)}{E} \Big( (1-2\nu)B - \frac{A}{r^{2}}\Big)

where :math:`A` and :math:`B` are calculated as

.. math::
    A = \frac{r_{i}^2 r_{o}^2 (P_{o} - P_{i})}{r_{o}^2 - r_{i}^2}

.. math::
    B = \frac{r_{i}^2P_{i} - r_{o}^2P_{o}}{r_{o}^2 - r_{i}^2}

where, :math:`r_{i}`, :math:`r_{o}`, and :math:`P_{i}`, :math:`P_{o}` are the internal and external radii and pressure loads, respectively. As a first example, 
we will perturb the evaluation points, :math:`r` which is an 10x1 vector with components linearly spaced between :math:`r_{i}` and :math:`r_{o}`. 
Let's set up the problem by first importing the necessary libraries, defining the function and a set of evaluation points.

.. jupyter-execute::

   import numpy as np
   import steppy as sp
   import matplotlib.pyplot as plt
   %matplotlib inline 
   
   # Define the function
   def radial_displacement(r):

       # Define model parameters
       E = 2100000
       nu = 0.28
       ri = 1
       ro = 2
       pi = 10
       po = 1000

       # Compute radial displacement
       A = (ri**2 * ro**2 * (po-pi))/(ro**2 - ri**2)
       B = ((ri**2 * pi) * (ro**2 * po))/(ro**2 - ri**2)
       term1 = (r*(1+nu))/E
       term2 = (1-(2*nu))*B
       term3 = A/(r**2)
       u_r = term1*(term2 - term3)
       return u_r

   # Define the evaluation points
   r = np.array([np.linspace(1,2, num=10)])

The analytical displacement against the radial cooordinate is shown by executing the following code snippet.

.. jupyter-execute::

    # Compute the radial displacement
    radial_displacement_array = radial_displacement(r)

    # Initialize figure
    plt.figure(figsize=(5,5), dpi=300)

    # Plot data
    plt.plot(r[0,:], radial_displacement_array[0,:], '-o')

    # Plot settings
    plt.xlabel('Radial cooordinate, $r$')
    plt.ylabel('Radial displacement, $u_{r}(r)$')
    plt.tight_layout()
    plt.show()

The partial derivative of the radial displacement with respect to radial cooordinate, :math:`\frac{\partial u_{r}(r)}{\partial r}`.
Note that :math:`r_{i}` and :math:`r_{o}` remain constant when the perturbation is applied to :math:`r`.
The Curtis-Reid, Gill-Murray and AutoDX are used to compute the partial derivative with finite differences. The analytical derivative is plotted as a verification for each method.

.. math::
    \frac{\partial u_{r}(r)}{\partial r} = \Big( \frac{(1+\nu)(1-2\nu)B}{E} \Big) + \frac{1}{r^{2}}\Big( \frac{A(1+\nu)}{E} \Big)


.. jupyter-execute::

    # Define the analytical derivative
    def radial_displacement_dudr(r):

        # Define model parameters
        E = 2100000
        nu = 0.28
        ri = 1
        ro = 2
        pi = 10
        po = 1000 

        # Compute radial displacement derivative
        A = (ri**2 * ro**2 * (po-pi))/(ro**2 - ri**2)
        B = ((ri**2 * pi) * (ro**2 * po))/(ro**2 - ri**2)
        term1 = ((1+nu)*(1-(2*nu))*B)/(E)
        term2 = 1/(r**2)
        term3 = (A*(1+nu))/(E)
        u_r = term1 + (term2*term3)
        return u_r

    # Compute analytical derivative array
    dudr_true = radial_displacement_dudr(r)

    # Compute derivative array with Curtis-Reid, Gill-Murray and AutoDX method
    print('Running the Curtis-Reid Method...')
    h_opt_CR, deriv_CR = sp.curtis_reid(radial_displacement, r, verbose=True)
    print(f'Optimal step size: {h_opt_CR}')

    print('Running the Gill-Murray Method...')
    h_opt_GM, deriv_GM = sp.gill_murray(radial_displacement, r, verbose=True)
    print(f'Optimal step size: {h_opt_GM}')

    print('Running the AutoDX Method...')
    h_opt_ADX, deriv_ADX = sp.auto_dx(radial_displacement, r, verbose=True, eps=1e0)
    print(f'Optimal step size: {h_opt_ADX}')

    # Initialize figure
    plt.figure(figsize=(5,5), dpi=300)

    # Plot data
    plt.plot(r[0,:], dudr_true[0,:], 'k', label='Analytical')
    plt.plot(r[0,:], deriv_CR[0,:], '^', label='Curtis-Reid')
    plt.plot(r[0,:], deriv_GM[0,:], 'x', label='Gill-Murray')
    plt.plot(r[0,:], deriv_ADX[0,:], 'd', label='AutoDX')

    # Plot settings
    plt.xlabel('Radial cooordinate, $r$')
    plt.ylabel(r'$\frac{\partial u_{r}(r)}{\partial r}$', fontsize=18)
    plt.tight_layout()
    plt.legend()
    plt.show()

Although the trend is not exactly a flat line, the magnitude of the derivative profile using all 3 methods does not change signficantly. 

Results
-------

Here are the results