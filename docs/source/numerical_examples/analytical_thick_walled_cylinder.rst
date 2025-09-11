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
       E = 200000
       nu = 0.31
       ri = 10
       ro = 20
       pi = 100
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
   r = np.linspace(10, 20, num=10)

Results
-------

Here are the results