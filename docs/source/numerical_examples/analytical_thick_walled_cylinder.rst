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
    def radial_displacement(PARAMS):

        # Define model parameters
        E = PARAMS[0]
        nu = PARAMS[1]
        ri = PARAMS[2]
        ro = PARAMS[3]
        pi = PARAMS[4]
        po = PARAMS[5]

        # Define the 1d mesh
        r_points = np.linspace(ri, ro, num=20)

        # Compute radial displacement
        A = ((ri**2)*(ro**2)*(po-pi))/((ro**2)-(ri**2))
        B = (((ri**2)*pi) - ((ro**2)*po) )/((ro**2)-(ri**2))
        u_r = ((r_points*(1+nu))/E)*((1-(2*nu))*B - (A/(r_points**2)))

        return u_r

The analytical displacement against the radial cooordinate is shown by executing the following code snippet.

.. jupyter-execute::

    # Define the scalar parameters
    E = 2100000
    nu = 0.28
    ri = 1
    ro = 2
    pi = 10
    po = 1000

    # Store input parameters in array
    PARAMS = np.array([E, nu, ri, ro, pi, po])

    # Define the 1d mesh
    r_points = np.linspace(ri, ro, num=20)

    # Compute radial displacement
    radial_displacement_array = radial_displacement(PARAMS)

    # Initialize figure
    plt.figure(figsize=(5,5), dpi=300)

    # Plot data
    plt.plot(r_points, radial_displacement_array, '-o')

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

    # Compute optimal step sizes are derivatives with AutoDX
    print('Running the AutoDX Method...')
    h_opt_ADX, deriv_ADX = sp.auto_dx(radial_displacement, PARAMS, verbose=True, max_function_calls=1e5)

Now let's see what the AutoDX algorithm returned

.. jupyter-execute::
    
    print(f'Optimal step sizes: {h_opt_ADX}')
    print(f'Derivatives: {deriv_ADX}')

Now let's visualize the derivative plots

.. jupyter-execute::

    # Initialize figure
    fig, ax = plt.subplots(6, 1, figsize=(8,17), dpi=300)

    # Select parameter ID
    param_ids = np.array([0, 1, 2, 3, 4, 5])
    deriv_param_labels = [r"$\frac{\partial u_{r}}{\partial E}$",
                          r"$\frac{\partial u_{r}}{\partial \nu}$",
                          r"$\frac{\partial u_{r}}{\partial r_{i}}$",
                          r"$\frac{\partial u_{r}}{\partial r_{o}}$",
                          r"$\frac{\partial u_{r}}{\partial p_{i}}$",
                          r"$\frac{\partial u_{r}}{\partial p_{o}}$"]

    # Plot data
    for param_id in param_ids:

        # First y-axis (left)
        ax[param_id].plot(r_points, deriv_ADX[param_id, :], 'bo-')
        ax[param_id].set_xlabel('Radial cooordinate, $r$')
        ax[param_id].set_ylabel(f'{deriv_param_labels[param_id]}', fontsize=16)
        ax[param_id].tick_params(axis="y", labelcolor="blue")

    # Plot settings
    plt.tight_layout()
    plt.show()

Results
-------

Here are the results