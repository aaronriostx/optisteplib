Optimal Step Size for Multivariate Functions
============================================

Another consideration for optimal step size selection is determining the optimal step size for each input parameter in a function.
Assume that a function depends on a vector of input parameter, :math:`\textbf{x}`

.. math::
    f(\textbf{x}) = f(x_{1}, x_{2}, ..., x_{n})

The objective is to find the optimal step size for each input parameter that minimizes the error of the finite difference derivative with respect to each input parameter.
For instance, if the multivariate function returns a scalar output, then the error is represented as a vector

.. math::
    \textbf{e} = [e_{(f,x_{1})}, e_{(f,x_{2})}, ..., e_{(f,x_{n})}]^{\textbf{T}}

where the subscript :math:`(f,x_{n})` represents the partial derivative of the function with respect to an input parameter, :math:`\frac{\partial f(\textbf{x}) }{\partial x_{n}}`.
If the function returns a vector output of length, :math:`m`, then the error is represented as an array instead.

.. math::
    \textbf{e} =\left[\begin{array}{ccc}
        [e_{(f_{1},x_{1})} & \cdots & e_{(f_{m},x_{1})]} \\
        \vdots & \ddots & \vdots \\
        [e_{(f_{1},x_{n})} & \cdots & e_{(f_{m},x_{n})]}
        \end{array}\right]

An error norm metric can be used to find the optimal step size for each input parameter. For instance, if the :math:`p`-norm metric is used

.. math::
    || \textbf{E}^{(f(\textbf{x}))} ||_{p} = \Bigg[ || \textbf{E}^{(f_{1,..,m},x_{1})} ||_{p},|| \textbf{E}^{(f_{1,..,m},x_{2})} ||_{p}, ..., || \textbf{E}^{(f_{1,..,m},x_{n})} ||_{p} \Bigg]^{\textbf{T}}

The optimal step size methods will find the vector :math:`\textbf{h}_{opt}` such that each component in :math:`|| \textbf{E}^{(f(\textbf{x}))} ||_{p}` is minimized.
As a result, the optimal step size vector, :math:`\textbf{h}_{opt}`, is returned

.. math::
    \textbf{h}_{opt} = [h_{opt}^{(x_{1})}, h_{opt}^{(x_{2})}, ..., h_{opt}^{(x_{n})}]

and the array containing accurate finite difference derivative vectors with respect to each input parameter.

.. math::
    f'(\textbf{x}) =\left[\begin{array}{ccc}
        [(f_{1},x_{1}) & \cdots & (f_{m},x_{1})] \\
        \vdots & \ddots & \vdots \\
        [(f_{1},x_{n})  & \cdots & (f_{m},x_{n})]
        \end{array}\right]