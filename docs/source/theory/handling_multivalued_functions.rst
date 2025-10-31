Handling Multivariate Vector Functions
======================================

In most cases, the function being differentiated may be a function of multiple input parameters and returns multiple outputs.
For example, in the finite element method, a simulation typically returns
stress, strain and displacement field variables across multiple nodes that are dependent on material properties, boundary conditions, etc.
In these cases, the finite difference method can be used to compute the partial derivative of the response vector by perturbing input parameters of the function.

Let the function :math:`\mathbf {f}` take in :math:`m` input parameters and returns :math:`n` responses.

.. math::
   \mathbf {f} : \mathbb {R} ^{m}\to \mathbb {R} ^{n}

where

.. math::
   \mathbf{x} = \begin{bmatrix} x_{1} \\ x_{2} \\ \vdots \\ x_{m} \end{bmatrix} \in \mathbb {R} ^{m}

and the response vector is:

.. math::
   \mathbf{f}(\mathbf{x}) = \begin{bmatrix} f_{1}(\mathbf{x}) \\ f_{2}(\mathbf{x})  \\ \vdots \\ f_{n}(\mathbf{x}) \end{bmatrix} \in \mathbb {R} ^{n}

The partial derivatives of the response with respect to all input parameters can be computed using a Jacobian matrix. For convenience, the Jacobian is transposed.

.. math::
   \mathbf{J_{\mathbf{f}}}^{\mathbf{T}} = \begin{bmatrix} \frac{\partial f_1}{\partial x_1}(x) & \frac{\partial f_2}{\partial x_1}(x) & \cdots & \frac{\partial f_n}{\partial x_1}(x) \\ \frac{\partial f_1}{\partial x_2}(x) & \frac{\partial f_2}{\partial x_2}(x) & \cdots & \frac{\partial f_n}{\partial x_2}(x) \\ \vdots & \vdots & \ddots & \vdots \\ \frac{\partial f_1}{\partial x_m}(x) & \frac{\partial f_2}{\partial x_m}(x) & \cdots & \frac{\partial f_n}{\partial x_m}(x) \end{bmatrix} \in \mathbb {R} ^{m \times n}

Each component in :math:`\mathbf{J_{\mathbf{f}}}^{\mathbf{T}}` is computed using a finite difference method. Therefore, a step size is defined for each perturbed input parameter.

.. math::
   \mathbf{h} = \begin{bmatrix} h_{x_{1}} \\ h_{x_{2}}  \\ \vdots \\ h_{x_{m}}  \end{bmatrix} \in \mathbb {R} ^{m}

A forward or central finite difference method is used compute each component in :math:`\mathbf{J_{\mathbf{f}}}^{\mathbf{T}}`

.. math::
   \frac{\partial \mathbf{f}}{\partial x_i} \approx \frac{\mathbf{f}(\mathbf{x} + h_{x_{i}}e_i) - \mathbf{f}(\mathbf{x})}{h_{x_{i}}}

.. math::
   \frac{\partial \mathbf{f}}{\partial x_i} \approx \frac{\mathbf{f}(\mathbf{x} + h_{x_{i}}e_i) - \mathbf{f}(\mathbf{x} - h_{x_{i}}e_i)}{2h_{x_{i}}}

where :math:`e_i` is the standard basis vector. There are many ways to estimate the error of each component in :math:`\mathbf{J_{\mathbf{f}}}^{\mathbf{T}}`.
The error estimate depends on the optimal step size algorithm being used. In general, the error estimate of the Jacobian can be represented as

.. math::
   \mathbf{E}(\mathbf{J_{\mathbf{f}}}^{\mathbf{T}}) = \begin{bmatrix} \epsilon_{f_1, x_1} & \epsilon_{f_2, x_1} & \cdots & \epsilon_{f_n, x_1} \\ \epsilon_{f_1, x_2} & \epsilon_{f_2, x_2} & \cdots & \epsilon_{f_n, x_2} \\ \vdots & \vdots & \ddots & \vdots \\ \epsilon_{f_1, x_m} & \epsilon_{f_2, x_m} & \cdots & \epsilon_{f_n, x_m} \end{bmatrix} \in \mathbb {R} ^{m \times n}



From a cost perspective, Iott and Haftka (1985) recommends to find a single step size that is acceptable for each row in :math:`\mathbf{E}(\mathbf{J_{\mathbf{f}}}^{\mathbf{T}})`.
In these cases, the norm of each row in :math:`\mathbf{E}(\mathbf{J_{\mathbf{f}}}^{\mathbf{T}})` can be used to find a suitable step size.

.. math::
   || \mathbf{E}(\mathbf{J_{\mathbf{f}}}^{\mathbf{T}}) || = \begin{bmatrix} || \textbf{E} ||_{x_{1}} \\ || \textbf{E} ||_{x_{2}}  \\ \vdots \\ || \textbf{E} ||_{x_{m}}  \end{bmatrix} \in \mathbb {R} ^{m}

Each implemented optimal step size selection method utilizes a different error metric to find the optimal step size.
Currently, all implemented methods utilize a default L2 Error norm to find a single step size for each perturbed input parameter.
NumPy's ``np.linalg.norm`` module allows a user to select which error norm to use.
This module is used as optional arguments in the optimal step size tools API, see :ref:`optimal-step-size-selection-tools`.
For more information on error norms, see the next section.

Error Norms
===========

L1 Error Norm
-------------

.. math::
   || \textbf{E} ||_{1} = \sum_{i=1}^{N} \left| e_{i} \right|

The L1 error norm is simply a summation of the absolute value of each component in vector :math:`textbf{e}`. This norm is also referred to as
the Taxicab or Manhattan norm in that it measures total distance from the origin to a given point. 

L2 Error Norm
-------------

.. math::
   || \textbf{E} ||_{2} = \sqrt{N} e_{rms} =\sqrt{ \sum_{i=1}^{N} e_{i}^{2} }

The L2 error norm (also known as the Euclidean norm) is a very commonly used norm in engineering and physics applications. 

:math:`p`-Norm
--------------

.. math::
   || \textbf{E} ||_{p} = \Bigg( \sum_{i=1}^{N} |e_{i}|^{p} \Bigg)^{1/p}

The :math:`p`-norm is a generalized version of the L1 and L2 error norms. As :math:`p \rightarrow \infty`, the error norm approachs the maximum error norm shown below.

Maximum Error Norm
------------------

.. math::
   || \textbf{E} ||_{\infty} = \max _{1 \leq i \leq N} \left| e_{i} \right|

This error norm is useful in cases where local errors may be catastrophic in the model. This error norm ensures that all the error components are equal or below some global error tolerance.