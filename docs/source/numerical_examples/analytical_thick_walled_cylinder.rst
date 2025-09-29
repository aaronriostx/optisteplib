.. _analytical-thick-walled-cylinder:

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
    import optistep as opti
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
        r_points = np.linspace(10, 20, num=20)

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
    ri = 10
    ro = 20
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

In addition, we can compute the analtyical partial derivatives which can be used to check how much true error we obtained using the finite differences.

.. jupyter-execute::

    def dudE_analytical(PARAMS):

        # Define model parameters
        E = PARAMS[0]
        nu = PARAMS[1]
        ri = PARAMS[2]
        ro = PARAMS[3]
        pi = PARAMS[4]
        po = PARAMS[5]

        # Define the 1d mesh
        r_points = np.linspace(10, 20, num=20)

        A = (ri**2*ro**2*(po-pi))/(ro**2 - ri**2)
        B = (ri**2*pi - ro**2*po)/(ro**2 - ri**2)

        deriv = -((nu+1)/(E**2*r_points))*(B*r_points**2*(-2*nu+1) - A)
        return deriv

    def dudv_analytical(PARAMS):

        # Define model parameters
        E = PARAMS[0]
        nu = PARAMS[1]
        ri = PARAMS[2]
        ro = PARAMS[3]
        pi = PARAMS[4]
        po = PARAMS[5]

        # Define the 1d mesh
        r_points = np.linspace(10, 20, num=20)

        A = (ri**2*ro**2*(po-pi))/(ro**2 - ri**2)
        B = (ri**2*pi - ro**2*po)/(ro**2 - ri**2)

        deriv = (-B*r_points**2 - 4*B*r_points**2*nu - A)/(E*r_points)
        return deriv

    def dudri_analytical(PARAMS):

        # Define model parameters
        E = PARAMS[0]
        nu = PARAMS[1]
        ri = PARAMS[2]
        ro = PARAMS[3]
        pi = PARAMS[4]
        po = PARAMS[5]

        # Define the 1d mesh
        r_points = np.linspace(10, 20, num=20)

        D = - ri**2 + ro**2  # denominator

        term1 = 2 * pi * ri * (1 - 2*nu) / D
        term2 = 2 * ri * (1 - 2*nu) * (pi * ri**2 - po * ro**2) / D**2
        term3 = -2 * ri**3 * ro**2 * (-pi + po) / (r_points**2 * D**2)
        term4 = -2 * ri * ro**2 * (-pi + po) / (r_points**2 * D)

        return r_points * (nu + 1) * (term1 + term2 + term3 + term4) / E

    def dudro_analytical(PARAMS):

        # Define model parameters
        E = PARAMS[0]
        nu = PARAMS[1]
        ri = PARAMS[2]
        ro = PARAMS[3]
        pi = PARAMS[4]
        po = PARAMS[5]

        # Define the 1d mesh
        r_points = np.linspace(10, 20, num=20)

        D = - ri**2 + ro**2  # denominator

        term1 = -2 * po * ro * (1 - 2*nu) / D
        term2 = -2 * ro * (1 - 2*nu) * (pi * ri**2 - po * ro**2) / D**2
        term3 = 2 * ri**2 * ro**3 * (-pi + po) / (r_points**2 * D**2)
        term4 = -2 * ri**2 * ro * (-pi + po) / (r_points**2 * D)

        return r_points * (nu + 1) * (term1 + term2 + term3 + term4) / E

    def dudpi_analytical(PARAMS):

        # Define model parameters
        E = PARAMS[0]
        nu = PARAMS[1]
        ri = PARAMS[2]
        ro = PARAMS[3]
        pi = PARAMS[4]
        po = PARAMS[5]

        # Define the 1d mesh
        r_points = np.linspace(10, 20, num=20)

        first_term = (r_points*(1+nu))/E
        second_term = (ri**2*ro**2)/(r_points**2*(ro**2 - ri**2))
        third_term = (ri**2*(1-2*nu))/(ro**2 - ri**2)

        deriv = first_term*(second_term + third_term)
        return deriv

    def dudpo_analytical(PARAMS):

        # Define model parameters
        E = PARAMS[0]
        nu = PARAMS[1]
        ri = PARAMS[2]
        ro = PARAMS[3]
        pi = PARAMS[4]
        po = PARAMS[5]

        # Define the 1d mesh
        r_points = np.linspace(10, 20, num=20)

        first_term = (r_points*(1+nu))/E
        second_term = (ri**2*ro**2)/(r_points**2*(ro**2 - ri**2))
        third_term = (ro**2*(1-2*nu))/(ro**2 - ri**2)

        deriv = first_term*(-second_term - third_term)
        return deriv

Now let's construct the analytical jacobian based off the analtyical partial derivative functions.

.. jupyter-execute::

    # Initialize analytical jacobian
    J = np.zeros((6, 20))

    # Create a list of functions
    f_array = [dudE_analytical, dudv_analytical,
               dudri_analytical, dudro_analytical,
               dudpi_analytical, dudpo_analytical]

    for i in range(6):
        J[i] = f_array[i](PARAMS)

Computing derivatives with optimal step size methods
----------------------------------------------------

.. jupyter-execute::

    # Compute optimal step sizes are derivatives with Curtis-Reid and AutoDX

    print('Running the Curtis-Reid Method...')
    h_opt_CR, deriv_CR = opti.curtis_reid(radial_displacement, PARAMS, verbose=True, max_function_calls=1e5)

    print('Running the Gill-Murray Method...')
    h_opt_GM, deriv_GM = opti.gill_murray(radial_displacement, PARAMS, verbose=True, max_function_calls=1e5)

    print('Running the AutoDX Method...')
    h_opt_ADX, deriv_ADX = opti.auto_dx(radial_displacement, PARAMS, verbose=True, max_function_calls=1e5)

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

        # First y-axis
        ax[param_id].plot(r_points, J[param_id, :], 'k', label='Analytical')
        ax[param_id].scatter(r_points, deriv_CR[param_id, :], marker='o', facecolors='none', edgecolors='red', label='Curtis-Reid', zorder=2)
        ax[param_id].scatter(r_points, deriv_GM[param_id, :], marker='+', label='Gill-Murray', zorder=2)
        ax[param_id].scatter(r_points, deriv_ADX[param_id, :], marker='x', label='AutoDX', zorder=2)
        ax[param_id].set_xlabel('Radial cooordinate, $r$')
        ax[param_id].set_ylabel(f'{deriv_param_labels[param_id]}', fontsize=16)
        ax[param_id].tick_params(axis="y")
        ax[param_id].legend()

    # Plot settings
    plt.tight_layout()
    plt.show()

Post-processing for parameter contribution
------------------------------------------

Now that we have extracted the partial derivatives of radial displacement, we can compute a normalized sensitivity, :math:`S_{X_{i}}^{u_{r}}`.

.. math::
    S_{X_{i}}^{u_{r}} = \frac{\partial u_{r}}{\partial X_{i}} \frac{X_{i}}{\text{max}(|u_{r}|)}

where :math:`\frac{\partial u_{r}}{\partial X_{i}}` is the partial derivative vector of radial displacement with respect to the perturbed input parameter and :math:`X_{i}`, is the nominal parameter input value.
The normalized sensitivities can be easily computed with the data provided, see below:

.. jupyter-execute::

    # Set parameter labels for plot
    param_labels = [r"$E$", r"$\nu$", r"$r_{i}$", r"$r_{o}$", r"$p_{i}$", r"$p_{o}$"]

    # Compute the absolute maximum radial displacement
    max_ur = np.max(np.abs(radial_displacement_array))

    # Compute the normalized sensitivities (using the derivatives computed by Curtis-Reid).
    normalizing_factor = np.abs((PARAMS*max_ur).reshape(-1, 1))
    sensitivities = normalizing_factor*deriv_CR
    print(sensitivities)

    # Get absolute values for plotting stacked bar
    abs_sensitivities = np.abs(sensitivities)

    # Initialize figure
    plt.figure(figsize=(10, 5), dpi=300)

    # Loop through each row and plot stacked bar chart
    bottom = np.zeros(abs_sensitivities.shape[1])
    for idx, row in enumerate(abs_sensitivities):
        plt.bar(r_points, row, bottom=bottom, label=param_labels[idx])
        bottom += row
    
    # Plot settings
    plt.xlabel('Radial cooordinate, $r$')
    plt.ylabel('Abs. Sensitivity, $|S_{X_{i}}^{u_{r}}|$')
    plt.legend()
    plt.tight_layout()
    plt.show()