Handling Multivalued Functions
==============================

It is most often the case where functions return multiple outputs. For example, in the finite element method, a simulation typically returns
stress, strain and displacement field variables across multiple nodes. In these cases, the finite difference method can be used to 
compute the partial derivative of the response vector by perturbing input parameters of the function. Iott and Haftka (1985) recommends to 
find a single step size that is acceptable for all components in the partial derivative response vector from a computational efficiency perspective.
Therefore, a single acceptable step size can be used to minimize the norm of the error of the partial derivative response vector.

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

The implemented optimal step size algorithms in the StepPyLib utilize an L2 error norm is set as default (except the Curtis-Reid method) when differentiating 
multivalued functions. NumPy's ``np.linalg.norm`` module allows a user to select which error norm to use. This module is used as optional arguments in the optimal step size tools API, see :ref:`optimal-step-size-selection-tools`.