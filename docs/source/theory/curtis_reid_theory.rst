Curtis-Reid Algorithm
=====================

The Curtis Reid algorithm utilizes a ratio, :math:`u`, between the truncation error, :math:`\varepsilon_{t}`, and roundoff error, :math:`\varepsilon_{r}`. The following equations and algorithm descriptions are summarized here for convenience.

.. math::
   u=\frac{\varepsilon_{t}}{\varepsilon_{r}}

In the ideal case, the optimal step size would balance these two error terms, resulting in :math:`u = 1`. However, Curtis et al. recommend that the ratio be bounded between :math:`[10, 1000]`, but generally aim for :math:`u_{aim} = 100`, resulting in a step size that minimizes both truncation and roundoff errors.

The conservative estimate for the truncation error, :math:`\hat{\varepsilon_{t}}`, is computed using two finite difference estimates from two different sampling schemes:

.. math::
   |\hat{\varepsilon_{t}}| = |\hat{f'_{CD}(x,h)} - \hat{f'_{FD}(x,h)}|

where :math:`\hat{f'_{FD}(x,h)}` and :math:`\hat{f'_{CD}(x,h)}`, are the forward and central difference derivative estimates.

The roundoff error estimate, :math:`\hat{\varepsilon_{r}}`, is:

.. math::
   |\hat{\varepsilon_{r}}| = \frac{1}{2} \frac{|f(x)| \delta}{h}

where :math:`\delta` is the machine precision.

Initialization
--------------

The algorithm first initializes the step size and sets a range to prevent infinite looping:

.. math::
   h_{0} = |x| \sqrt[3]{\delta}

.. math::
   [h_{min}, h_{max}] = h_{0} [10^{-3}, 10^{3}]

Then, using the truncation and roundoff error estimates, the error ratio :math:`u` is computed. If :math:`u \in [10, 1000]`, the algorithm terminates with :math:`h_{0}` as the accepted optimal step size.

Otherwise, the next step size is defined as:

.. math::
   h_{1} = h_{0} \sqrt{\frac{u_{aim}}{\max(u, 1)}}

where :math:`u_{aim} = 100`.

Additional checks are performed to prevent infinite looping:

- If :math:`h_{1} = h_{0}`, terminate with :math:`h_{1}`.
- If :math:`h_{1} \ge h_{max}`, set :math:`h_{1} = h_{max}`.
- If :math:`h_{1} \le h_{min}`, set :math:`h_{1} = h_{min}`.

The algorithm iterates until exit conditions are met.

Limitations
-----------

Although the algorithm is straightforward, it is not generalized for higher-order derivatives. These formulations apply only to optimal step size estimation for first-order central difference derivatives of :math:`O(h^{2})`.
This method also assumes the function being numerically differentiated is well-conditioned, i.e., :math:`\epsilon = \delta = 2^{-53}`.