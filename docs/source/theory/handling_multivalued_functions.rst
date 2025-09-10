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

L2 Error Norm
-------------

.. math::
   || \textbf{E} ||_{2} = \sqrt{N} e_{rms} =\sqrt{ \sum_{i=1}^{N} e_{i}^{2} }

Maximum Error Norm
------------------

.. math::
   || \textbf{E} ||_{\infty} = \max _{1 \leq i \leq N} \left| e_{i} \right|

:math:`p`-Norm
--------------

.. math::
   || \textbf{E} ||_{p} = \Bigg( \sum_{i=1}^{N} |e_{i}|^{p} \Bigg)^{1/p}
