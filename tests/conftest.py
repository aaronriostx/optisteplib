"""Pytest fixtures for optistep tests"""
import pytest
import numpy as np


@pytest.fixture
def simple_quadratic():
    """Simple quadratic function with known derivative

    f(x) = x^2
    f'(x) = 2x
    """
    def f(x):
        return x[0]**2

    def derivative(x):
        return 2*x

    return f, derivative


@pytest.fixture
def simple_cubic():
    """Simple cubic function with known derivative

    f(x) = x^3
    f'(x) = 3x^2
    """
    def f(x):
        return x[0]**3

    def derivative(x):
        return 3*x**2

    return f, derivative


@pytest.fixture
def polynomial_multivariate():
    """Multivariate polynomial with known derivatives

    f(x) = x0^2 + 2*x1^2 + 3*x2^2
    df/dx0 = 2*x0
    df/dx1 = 4*x1
    df/dx2 = 6*x2
    """
    def f(x):
        return x[0]**2 + 2*x[1]**2 + 3*x[2]**2

    def derivative(x):
        return np.array([2*x[0], 4*x[1], 6*x[2]])

    return f, derivative


@pytest.fixture
def exponential_function():
    """Exponential function with known derivative

    f(x) = exp(x)
    f'(x) = exp(x)
    """
    def f(x):
        return np.exp(x[0])

    def derivative(x):
        return np.exp(x)

    return f, derivative


@pytest.fixture
def trig_function():
    """Trigonometric function with known derivative

    f(x) = sin(x)
    f'(x) = cos(x)
    """
    def f(x):
        return np.sin(x[0])

    def derivative(x):
        return np.cos(x)

    return f, derivative


@pytest.fixture
def ishigami_function():
    """Ishigami benchmark function

    f(x) = sin(x0) + a*sin(x1)^2 + b*x2^4*sin(x0)
    """
    def f(x, a=7, b=0.05):
        return np.sin(x[0]) + a*(np.sin(x[1]))**2 + b*x[2]**4*np.sin(x[0])

    return f


@pytest.fixture
def multivalued_function():
    """Function returning multiple outputs"""
    def f(x):
        y1 = np.sin(x[0]) + np.exp(x[0]**2)
        y2 = np.cos(x[0])
        y3 = np.cos(x[0]**2)
        return np.array([y1, y2, y3])

    return f


@pytest.fixture
def evaluation_points():
    """Common evaluation points for testing"""
    return {
        'scalar': np.array([1.0]),
        'multi_2d': np.array([1.0, 2.0]),
        'multi_3d': np.array([1.0, 2.0, 3.0]),
        'zero': np.array([0.0]),
        'negative': np.array([-1.0]),
        'negative_multi': np.array([-1.0, -2.0]),
        'small': np.array([1e-10]),
        'large': np.array([10.0])  # Use 10 instead of 100 for better numerical stability
    }


@pytest.fixture
def default_tolerances():
    """Default tolerances for numerical tests"""
    return {
        'high_accuracy': 1e-6,
        'medium_accuracy': 1e-4,
        'low_accuracy': 1e-2,
        'relative_tolerance': 0.01  # 1%
    }
