AutoDX Algorithm
================

The AutoDX algorithm was developed and extensively tested to compute the optimal step size, :math:`h_{opt}`, for arbitrary-order finite difference derivatives.

Total Error Model
-----------------

The general form of the total error, :math:`E(x,h)`, is the sum of truncation and roundoff error terms:

.. math::
   E(x,h) = \underbrace{|C_{n}|h^{n}}_{\text{truncation error}} + \underbrace{\frac{\epsilon|F_{\epsilon}|+\delta|F_{\delta}|}{h^{d}}}_{\text{roundoff error}}

Where:

- :math:`|C_{n}|` is the truncation error coefficient  
- :math:`n` is the order of accuracy  
- :math:`\epsilon`, :math:`|F_{\epsilon}|` are the condition error and its coefficient  
- :math:`\delta`, :math:`|F_{\delta}|` are the cancellation error and its coefficient  
- :math:`d` is the order of the derivative being approximated

Error Behavior in Logspace
--------------------------

To analyze error behavior, the algorithm observes :math:`E(x,h)` in logspace:

.. math::
   \ln E(x, h)= 
   \begin{cases}
   \ln \left(\epsilon|F_\epsilon|+\delta|F_\delta|\right) - d \ln h & h \ll h_{\mathrm{opt}} \\
   \ln |C_n| + n \ln h & h \gg h_{\mathrm{opt}}
   \end{cases}

Mathur shows that the truncation error slope is typically equal to :math:`n`.

Initialization
--------------

The initial step size :math:`h_0` is chosen to ensure the algorithm starts in the truncation-dominated region. It is rounded up to the nearest power of 2:

.. math::
   h_0 = 2^{\lceil p \rceil}

.. math::
   p = \frac{\ln(eps(1 + |x|))}{\ln(2)}

Where `eps` is a user-defined scale factor. If `eps = 1`, the step size is absolute; otherwise, it's relative.

Step Size Reduction
-------------------

A user-defined step size ratio :math:`t` is used to compute the next step size:

.. math::
   t = \frac{h_{i+1}}{h_i}, \quad h_i > h_{i+1}

Truncation Error Estimation
---------------------------

Given two successive step sizes, the truncation error estimate is:

.. math::
   TE_n(x, h_i) = \frac{FD_n^{(d)}(x, h_{i+1}) - FD_n^{(d)}(x, h_i)}{h_i^n - h_{i+1}^n} h_i^n = |C_n| h_i^n

Or, using the ratio :math:`t`:

.. math::
   TE_n(x, h_i) = \frac{FD_n^{(d)}(x, h_{i+1}) - FD_n^{(d)}(x, h_i)}{1 - t^n} h_i^n = |C_n| h_i^n

Example for first-order central difference:

.. math::
   FD_2^{(1)}(x, h_i) = \frac{f(x + h_i) - f(x - h_i)}{2h_i}

.. math::
   FD_2^{(1)}(x, h_{i+1}) = \frac{f(x + h_{i+1}) - f(x - h_{i+1})}{2h_{i+1}}

Truncation Error Slope
----------------------

The slope :math:`n_{TE}` is computed as:

.. math::
   n_{TE} = \frac{\ln(TE(x, h_{i+1}) / TE(x, h_i))}{\ln(h_{i+1} / h_i)}

Truncation Error Flag
---------------------

To determine if truncation error dominates:

.. math::
   TE_{\text{flag}} = 
   \begin{cases}
   \text{False}, & \text{if } n_{TE} \not\approx n \\
   \text{True}, & \text{if } n_{TE} \approx n
   \end{cases}

Using a tolerance :math:`n_{\text{tol}}`:

.. math::
   TE_{\text{flag}} = 
   \begin{cases}
   \text{False}, & \text{if } |n_{TE} - n| > n_{\text{tol}} \\
   \text{True}, & \text{if } |n_{TE} - n| \le n_{\text{tol}}
   \end{cases}

Optimal Step Size Correction
----------------------------

Once roundoff error begins to dominate, the last tested step size is stored as :math:`h_{opt,uncorr}`. A correction factor is applied:

.. math::
   h_{opt} = (t^*)^{-1/(n + d)} h_{opt,uncorr}

Where:

.. math::
   t^* = \frac{1 + (1/t)^d}{1 - t^n}

Advantages and Limitations
--------------------------

AutoDX does not require prior knowledge of the condition error :math:`\epsilon`. It operates entirely in the truncation region and returns an optimal step size when the truncation error slope deviates. However, it may require many function evaluations depending on the initial step size :math:`h_0` and the reduction ratio :math:`t`.
