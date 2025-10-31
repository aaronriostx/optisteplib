Gill-Murray Algorithm
=====================

Gill et al. propose an optimal step size selection routine by modeling the total error, :math:`E_{F}`, as the sum of truncation and roundoff error terms for a forward first-order finite difference derivative:

.. math::
   E_{F} = \underbrace{\frac{h}{2}|f''(\xi)|}_{\text{truncation error}} + \underbrace{\frac{2}{h}\varepsilon_{A}}_{\text{roundoff error}}

Here, :math:`\varepsilon_{A}` is the total absolute error bound. For analytical functions, :math:`\varepsilon_{A} = \delta = 2^{-53}`. However, for numerical functions, :math:`\varepsilon_{A}` is typically unknown.

To balance the error terms, differentiate Eq. above with respect to :math:`h`:

.. math::
   \frac{d(E_{F})}{dh} = \frac{1}{2}|f''(\xi)| - \frac{2}{h^2}\varepsilon_{A} = 0

Solving for :math:`h` yields:

.. math::
   h = h_{opt} = 2\sqrt{\frac{\varepsilon_{A}}{|f''(\xi)|}}

Although this closed-form expression exists, :math:`f''(\xi)` is often unknown. Moreover, the formula becomes problematic if :math:`f''(\xi) = 0`.

Conditional Error Bounds
------------------------

The algorithm seeks a "good" approximation of :math:`f'(x)` without excessive function evaluations. It targets a conditional error, :math:`\hat{c}(\boldsymbol{\Phi})`, bounded by:

.. math::
   0.001 < \hat{c}(\boldsymbol{\Phi}) < 0.1

Here, :math:`\boldsymbol{\Phi}` is the second-order central difference approximation of :math:`f''(\xi)`:

.. math::
   f''(\xi) \approx \boldsymbol{\Phi} = \frac{f(x + h_{s}) - 2f(x) + f(x - h_{s})}{h_{s}^2}

The relative condition error is:

.. math::
   \hat{c}(\boldsymbol{\Phi}) \equiv \frac{4\varepsilon_{A}}{h_{s}^2|\boldsymbol{\Phi}|}

Gill et al. note that :math:`|f''(x)|` is often similar in magnitude to:

.. math::
   |f''(x)| \sim \frac{1 + |f(x)|}{1 + |x|^2} \sim |\boldsymbol{\Phi}|

Substituting into the condition error equation and solving for :math:`h_{s}` gives:

.. math::
   h_{s} = 2(1 + |x|)\sqrt{\frac{\varepsilon_{A}}{1 + |f(x)|}}

Step Size Iteration
-------------------

Once :math:`h_{s}` is initialized, compute :math:`\boldsymbol{\Phi}` and :math:`\hat{c}(\boldsymbol{\Phi})`. If the condition error is within bounds, use :math:`\boldsymbol{\Phi}` to compute :math:`h_{opt}`. Otherwise, scale :math:`h_{s}` by an order of magnitude and repeat until bounds are satisfied.

Note that :math:`h_{opt}` may not minimize the true error of the forward FD approximation, as it depends on the bounds chosen for :math:`\hat{c}(\boldsymbol{\Phi})`.

Well-Scaled Case
----------------

Gill also presents a "well-scaled" case, assuming :math:`f` is nonzero and its derivatives are of similar magnitude.

The relative error bound is:

.. math::
   \varepsilon_{R} = \frac{\varepsilon_{A}}{|f|}

This represents the number of correct figures in :math:`f`, typically approximated by machine precision, :math:`\delta`. For analytic functions, :math:`\varepsilon_{R} \approx \delta`.

Thus, the optimal step size for forward FD becomes:

.. math::
   h_{opt} \sim \sqrt{\varepsilon_{R}} \approx \sqrt{\delta}

And for central difference:

.. math::
   h_{opt} \sim \sqrt[3]{\delta}

These are known as "rule-of-thumb" estimates for :math:`h_{opt}`. While easy to implement for first-order derivatives, generalizing to arbitrary-order finite difference derivatives is challenging due to dependence on higher-order derivatives and accuracy order.