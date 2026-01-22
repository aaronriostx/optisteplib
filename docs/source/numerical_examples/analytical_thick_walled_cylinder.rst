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
    plt.xlabel('Radial cooordinate, $r$ [m]', fontsize=16)
    plt.ylabel('Radial displacement, $u_{r}(r)$ [m]', fontsize=16)
    plt.tight_layout()
    plt.show()

In addition, we can compute the analtyical partial derivatives which can be used to check how much true error we obtained using the finite differences.
Now let's construct the analytical jacobian based off the analtyical partial derivative functions.

.. jupyter-execute::

    # Initialize analytical jacobian
    J = np.zeros((6, 20))

    # Create a list of functions
    f_array = [dudE_analytical, dudv_analytical,
               DuDri_analytical, DuDro_analytical,
               dudpi_analytical, dudpo_analytical]

    for i in range(6):
        J[i] = f_array[i](PARAMS)

Computing derivatives with optimal step size methods
----------------------------------------------------

.. jupyter-execute::

    # Let's also track the function calls from each method
    radial_displacement = opti.call_counter(radial_displacement)
    f_call_array = []

    # Compute optimal step sizes are derivatives with OptiStep

    print('Running the Curtis-Reid Method...')
    radial_displacement.reset_calls()
    h_opt_CR, deriv_CR = opti.curtis_reid(radial_displacement, PARAMS, verbose=True, max_function_calls=1e5)
    f_call_array.append(radial_displacement.calls)

    print('Running the Gill-Murray Method...')
    radial_displacement.reset_calls()
    h_opt_GM, deriv_GM = opti.gill_murray(radial_displacement, PARAMS, verbose=True, max_function_calls=1e5)
    f_call_array.append(radial_displacement.calls)

    radial_displacement.reset_calls()
    print('Running the AutoDX Method...')
    h_opt_ADX, deriv_ADX = opti.auto_dx(radial_displacement, PARAMS, verbose=True, max_function_calls=1e5)
    f_call_array.append(radial_displacement.calls)

    radial_displacement.reset_calls()
    print('Running the Projection Method...')
    h_opt_PROJ, deriv_PROJ = opti.projection_method(radial_displacement, PARAMS, verbose=True, max_function_calls=1e5)
    f_call_array.append(radial_displacement.calls)

Now let's visualize the derivative plots

.. jupyter-execute::

    # Initialize figure
    fig, axes = plt.subplots(2, 3, figsize=(12,6), dpi=300)
    axes = axes.flatten()

    # Select parameter ID
    param_ids = np.array([0, 1, 2, 3, 4, 5])
    deriv_param_labels = [r"$\frac{\partial u_{r}}{\partial E}$",
                          r"$\frac{\partial u_{r}}{\partial \nu}$",
                          r"$\frac{D u_{r}}{D r_{i}}$",
                          r"$\frac{D u_{r}}{D r_{o}}$",
                          r"$\frac{\partial u_{r}}{\partial P_{i}}$",
                          r"$\frac{\partial u_{r}}{\partial P_{o}}$"]

    # Plot data
    for i, ax in enumerate(axes):

        # First y-axis
        ax.plot(r_points, J[i, :], 'k', label='Analytical')
        ax.scatter(r_points, deriv_CR[i, :], marker='o', facecolors='none', edgecolors='red', label='Curtis-Reid', zorder=2)
        ax.scatter(r_points, deriv_GM[i, :], marker='+', label='Gill-Murray', zorder=2)
        ax.scatter(r_points, deriv_ADX[i, :], marker='x', label='AutoDX', zorder=2)
        ax.scatter(r_points, deriv_PROJ[i, :], marker='s', facecolor='none', edgecolor='purple', label='Proj. Method', zorder=2)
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
    
    method_labels = ["central", "forward", "central", "central"]

    # Plot data
    for i, ax in enumerate(axes):

        # Compute L2 norm against analytical data for each method
        relative_error_CR = np.abs(deriv_CR[i, :] - J[i, :])/np.abs(J[i, :])
        error_norm_CR = np.linalg.norm(relative_error_CR, ord=2)

        relative_error_GM = np.abs(deriv_GM[i, :] - J[i, :])/np.abs(J[i, :])
        error_norm_GM = np.linalg.norm(relative_error_GM, ord=2)

        relative_error_ADX = np.abs(deriv_ADX[i, :] - J[i, :])/np.abs(J[i, :])
        error_norm_ADX = np.linalg.norm(relative_error_ADX, ord=2)

        relative_error_PROJ = np.abs(deriv_PROJ[i, :] - J[i, :])/np.abs(J[i, :])
        error_norm_PROJ = np.linalg.norm(relative_error_PROJ, ord=2)

        # Plot it
        x = ['Curtis-Reid', 'Gill-Murray', 'AutoDX', 'Proj. Method']
        bars_data = [error_norm_CR, error_norm_GM, error_norm_ADX, error_norm_PROJ]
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
        ax.set_xticklabels(x, rotation=45, fontsize=8)

    # Plot settings
    plt.tight_layout()
    plt.show()

To summarize, we can see how many function calls each method used to compute the accurate derivative profiles.

.. jupyter-execute::

    for idx, method in enumerate(x):
        print(f'{method} function calls: {f_call_array[idx]}')

Post-processing for parameter contribution
------------------------------------------

Assume that all of the input parameters for the model are normally distributed with 10% coefficient of variation. Assume that the
mean for each input parameter is the nominal that was used. 

.. math::
    E \sim \mathcal{N}(2100000, 210000)

.. math::
    \nu \sim \mathcal{N}(0.28, 0.028)

.. math::
    r_{i} \sim \mathcal{N}(10, 1)

.. math::
    r_{o} \sim \mathcal{N}(20, 2)

.. math::
    P_{i} \sim \mathcal{N}(10, 1)

.. math::
    P_{o} \sim \mathcal{N}(1000, 100)   

We can compute the first-order Sobol indices as 

.. math::
    S_{i}[u_{r}] = \frac{\Big( \frac{\partial u_{r}}{\partial x_{i}} \Big)^{2} \text{Var}(x_{i})}{\sum_{i=1}^{r} \Big( \frac{\partial u_{r}}{\partial x_{i}} \Big)^{2} \text{Var}(x_{i})}

where :math:`r` is the number of perturbed input parameters (6 in this example).

.. jupyter-execute::

    # Assign variance of each parameter from COV
    COV = 0.10
    PARAMS_STD = PARAMS*COV

    # Compute the variance
    PARAMS_VAR = PARAMS_STD**2

Now, we can identify parameter contribution from the computed first-order sensitivities. Let's compute the first-order Sobol indices array.

.. jupyter-execute::

    DENOMINATOR = np.sum((deriv_CR**2)*PARAMS_VAR[:, np.newaxis], axis=0)
    SOBOL = np.zeros((6, 20))

    for idx, sobol_i in enumerate(SOBOL):
        SOBOL[idx, :] = (deriv_CR[idx]**2)*PARAMS_VAR[idx] / DENOMINATOR

.. jupyter-execute::

    # Set parameter labels for plot
    param_labels = [r"$S_{E}$", r"$S_{\nu}$", r"$S_{r_{i}}$", r"$S_{r_{o}}$", r"$S_{p_{i}}$", r"$S_{p_{o}}$"]

    # Initialize figure
    plt.figure(figsize=(8, 4), dpi=300)

    # Loop through each row and plot stacked bar chart
    bottom = np.zeros(SOBOL.shape[1])
    for idx, row in enumerate(SOBOL):
        plt.bar(r_points, row, bottom=bottom, label=param_labels[idx])
        bottom += row

    # Plot settings
    plt.xlabel('Radial cooordinate, $r$')
    plt.ylabel('Cumulative value of Sobol indices')
    plt.legend()
    plt.tight_layout()
    plt.show()