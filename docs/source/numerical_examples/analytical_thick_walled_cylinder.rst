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
   
    # Import the twc equations
    from examples.analytical_twc.twc_equations import *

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
    fig, axes = plt.subplots(2, 3, figsize=(12,6), dpi=300)
    axes = axes.flatten()

    # Select parameter ID
    param_ids = np.array([0, 1, 2, 3, 4, 5])
    deriv_param_labels = [r"$\frac{\partial u_{r}}{\partial E}$",
                          r"$\frac{\partial u_{r}}{\partial \nu}$",
                          r"$\frac{\partial u_{r}}{\partial r_{i}}$",
                          r"$\frac{\partial u_{r}}{\partial r_{o}}$",
                          r"$\frac{\partial u_{r}}{\partial P_{i}}$",
                          r"$\frac{\partial u_{r}}{\partial P_{o}}$"]

    # Plot data
    for i, ax in enumerate(axes):

        # First y-axis
        ax.plot(r_points, J[i, :], 'k', label='Analytical')
        ax.scatter(r_points, deriv_CR[i, :], marker='o', facecolors='none', edgecolors='red', label='Curtis-Reid', zorder=2)
        ax.scatter(r_points, deriv_GM[i, :], marker='+', label='Gill-Murray', zorder=2)
        ax.scatter(r_points, deriv_ADX[i, :], marker='x', label='AutoDX', zorder=2)
        ax.set_xlabel('Radial cooordinate, $r$')
        ax.set_ylabel(f'{deriv_param_labels[i]}', fontsize=16)
        ax.tick_params(axis="y")
        ax.legend()

    # Plot settings
    plt.tight_layout()
    plt.show()

Furthermore, we can also visualize the total error with respect to the analytical derivative quantities. 

.. jupyter-execute::

    # Initialize figure
    fig, axes = plt.subplots(2, 3, figsize=(12,6), dpi=300)
    axes = axes.flatten()
    error_y_labels = [r"$|| \mathbf{E} ||_{\mathbf{u_{r}},E}$",
                      r"$|| \mathbf{E} ||_{\mathbf{u_{r}},\nu}$",
                      r"$|| \mathbf{E} ||_{\mathbf{u_{r}},r_{i}}$",
                      r"$|| \mathbf{E} ||_{\mathbf{u_{r}},r_{o}}$",
                      r"$|| \mathbf{E} ||_{\mathbf{u_{r}},P_{i}}$",
                      r"$|| \mathbf{E} ||_{\mathbf{u_{r}},P_{o}}$"]
    
    method_labels = ["central", "forward", "central"]

    # Plot data
    for i, ax in enumerate(axes):

        # Compute L2 norm against analytical data for each method
        relative_error_CR = np.abs(deriv_CR[i, :] - J[i, :])/np.abs(J[i, :])
        error_norm_CR = np.linalg.norm(relative_error_CR, ord=2)

        relative_error_GM = np.abs(deriv_GM[i, :] - J[i, :])/np.abs(J[i, :])
        error_norm_GM = np.linalg.norm(relative_error_GM, ord=2)

        relative_error_ADX = np.abs(deriv_ADX[i, :] - J[i, :])/np.abs(J[i, :])
        error_norm_ADX = np.linalg.norm(relative_error_ADX, ord=2)

        # Plot it
        x = ['Curtis-Reid', 'Gill-Murray', 'AutoDX']
        bars_data = [error_norm_CR, error_norm_GM, error_norm_ADX]
        colors = ['green', 'orange', 'green']
        bars = ax.bar(x, bars_data, color=colors)

        for bar, label in zip(bars, method_labels): 
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,  # x: middle of the bar
                height/4,                        # y: halfway up the bar
                label,                             # text label
                ha='center', va='center',          # center alignment
                fontsize=8, color='black',        # text styling
                fontweight='bold'
                    )

        ax.set_ylabel(f'{error_y_labels[i]}', fontsize=16)
        ax.set_yscale('log')
        ax.set_ylim([10**(-16), 10**(0)])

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