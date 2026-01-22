Projection Method Algorithm
===========================

The projection method utilizes the AutoDX governing equation for the optimal step size :cite:`Mathur2012`. This method involves calibrating 
the coefficients that model the truncation, :math:`TE(x, h)`, and roundoff, :math:`RE(x, h)`, error terms. These two terms are set equal to each other.

.. math::
    TE(x, h) = RE(x, h)

:math:`TE(x, h)` is computed using the following equation

.. math::
    TE(x, h) = |C_{n}|h^{n}

where :math:`n` is the known order of accuracy (i.e. 1 for first-order forward and 2 for first-order central differences). The truncation error coefficient,
:math:`|C_{n}|`, is computed via Richardson extrapolation between two successive step sizes, :math:`h_{i}` and :math:`h_{i+1}`.

.. math::
    |C_{n}| = \frac{F D_n^{(d)}\left(x, h_{i+1}\right)-F D_n^{(d)}\left(x, h_{i}\right)}{h_{i}^n-h_{i+1}^n}

where :math:`FD_n^{(d)}` is the condensed notation for the finite difference method used. For example, :math:`FD_1^{(1)}` notes a first-order finite
difference method of order of accuracy, :math:`n=1` and order of derivative, :math:`d=1`. The truncation error coefficient, :math:`|C_{n}|`
is stored only once if  :math:`FD_n^{(d)}` at :math:`h_{i}` is in the valid truncation region determined by computing the truncation error slope, :math:`n_{TE}` and
comparing against the expected order of accuracy, :math:`n` and allowable tolerance, :math:`n_{\text{tol}}`.

.. math::
    n_{TE}=\frac{\ln(TE(x,h_{i+1})/TE(x,h_{i}))}{\ln(h_{i+1}/h_{i})}

.. math::
    \text{if } |n_{TE}-n| \le n_{\text{tol}} \longrightarrow \text{store } |C_{n}|

Otherwise, if :math:`|n_{TE}-n| > n_{\text{tol}}`, then the next step size tested is reduced by 1/2, also known as the step size reduction ratio, :math:`t`. Next, the roundoff
error is estimated

.. math::
    RE(x, h) = \frac{\epsilon|F_{\epsilon}| + \delta|F_{\delta}|}{h^{d}}

where :math:`\epsilon` and :math:`|F_{\epsilon}|` are the condition error and condition error coefficient and 
:math:`\delta` and :math:`|F_{\delta}|` are the cancellation error and cancellation error coefficient, respectively. The simplified forms of
the condition and cancellation error coefficients are based on a nominal function evaluation :math:`f_{0}` and the finite difference method used.
For convienence, the table is listed below, originally obtained from :cite:`Mathur2012`.

.. table:: Simlified forms of :math:`|F_{\epsilon}|` and :math:`|F_{\delta}|`, obtained from :cite:`Mathur2012`.
  :width: 65%
  :widths: auto
  :align: center

  +--------------+-----------+-----------+------------------------+---------------------------------+
  | Type         | :math:`d` | :math:`n` | :math:`|F_{\epsilon}|` | :math:`|F_{\delta}|`            |
  +==============+===========+===========+========================+=================================+
  | Backward     | 1         | 1         | :math:`2|f_{0}|`       | :math:`|f_{0}|`                 |
  +--------------+-----------+-----------+------------------------+---------------------------------+
  | Forward      | 1         | 1         | :math:`2|f_{0}|`       | :math:`|f_{0}|`                 |
  +--------------+-----------+-----------+------------------------+---------------------------------+
  | Central      | 1         | 2         | :math:`|f_{0}|`        | :math:`\frac{1}{2}|f_{0}|`      |
  +--------------+-----------+-----------+------------------------+---------------------------------+

The cancellation error, :math:`\delta` is set to machine precision (:math:`\delta=2^{-53}` for 64-bit systems) and the only unknown is the condition error, :math:`\epsilon`.
By default, :math:`\epsilon=\delta`, however it is recommended that the user specifies the condition error for numerical functions. For instance, if the function
being differentiated is a root-finding solver with a tolerance of :math:`10^{-5}`, the condition error should be set to that same value (:math:`\epsilon=10^{-5}`).
The optimal step size, :math:`h_{opt}` is computed using Mathur's closed-form equation

.. math::
    h_{opt} = \Big[\frac{d}{n} \frac{1}{|C_{n}|} (\epsilon |F_{\epsilon}| + \delta F_{\delta}) \Big]^{1/(n+d)}

After :math:`h_{opt}` is computed, then the corresponding finite difference derivative is computed. Before the algorithm exits, 
a truncation error estimate is computed at :math:`h_{opt}`. First, :math:`h_{opt}` is reduced using the step size reduction ratio, :math:`t`. 
By default, :math:`t` is set to :math:`\frac{1}{2}`. 

.. math::
    h_{i+1} = t h_{opt}

This reduced step size, :math:`h_{i+1}`, is used to compute the truncation error coefficient, :math:`|C_{n}|`.

.. math::
    |C_{n}| = \frac{F D_n^{(d)}\left(x, h_{i+1}\right)-F D_n^{(d)}\left(x, h_{opt}\right)}{h_{opt}^n-h_{i+1}^n}

and finally the truncation error at the optimal step size, :math:`TE(x, h_{opt})`.

.. math::
    TE(x, h_{opt}) = |C_{n}|h_{opt}^{n}


.. bibliography::
    :style: plain