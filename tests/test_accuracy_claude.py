"""Test derivative accuracy against analytical solutions"""
import numpy as np
import pytest
import optistep as opti


class TestQuadraticAccuracy:
    """Test accuracy for simple quadratic function"""

    def test_auto_dx_central_quadratic(self, simple_quadratic, evaluation_points, default_tolerances):
        """Test auto_dx with central differences on quadratic"""
        f, df = simple_quadratic
        x = evaluation_points['scalar']
        expected = df(x)[0]

        h_opt, deriv = opti.auto_dx(f, x, method='central')

        assert np.abs(deriv[0, 0] - expected) < default_tolerances['high_accuracy']
        assert h_opt[0] > 0

    def test_auto_dx_forward_quadratic(self, simple_quadratic, evaluation_points, default_tolerances):
        """Test auto_dx with forward differences on quadratic"""
        f, df = simple_quadratic
        x = evaluation_points['scalar']
        expected = df(x)[0]

        h_opt, deriv = opti.auto_dx(f, x, method='forward')

        # Forward differences are less accurate
        assert np.abs(deriv[0, 0] - expected) < default_tolerances['medium_accuracy']
        assert h_opt[0] > 0

    def test_curtis_reid_quadratic(self, simple_quadratic, evaluation_points, default_tolerances):
        """Test curtis_reid on quadratic"""
        f, df = simple_quadratic
        x = evaluation_points['scalar']
        expected = df(x)[0]

        h_opt, deriv = opti.curtis_reid(f, x)

        assert np.abs(deriv[0, 0] - expected) < default_tolerances['high_accuracy']
        assert h_opt[0] > 0

    def test_gill_murray_quadratic(self, simple_quadratic, evaluation_points, default_tolerances):
        """Test gill_murray on quadratic"""
        f, df = simple_quadratic
        x = evaluation_points['scalar']
        expected = df(x)[0]

        h_opt, deriv = opti.gill_murray(f, x)

        # Gill-Murray uses forward differences, less accurate
        assert np.abs(deriv[0, 0] - expected) < default_tolerances['medium_accuracy']
        assert h_opt[0] > 0

    def test_projection_method_quadratic(self, simple_quadratic, evaluation_points, default_tolerances):
        """Test projection_method on quadratic"""
        f, df = simple_quadratic
        x = evaluation_points['scalar']
        expected = df(x)[0]

        h_opt, deriv = opti.projection_method(f, x, method='central')

        assert np.abs(deriv[0, 0] - expected) < default_tolerances['high_accuracy']
        assert h_opt[0] > 0


class TestCubicAccuracy:
    """Test accuracy for cubic function"""

    def test_auto_dx_cubic(self, simple_cubic, evaluation_points, default_tolerances):
        """Test auto_dx on cubic function"""
        f, df = simple_cubic
        x = evaluation_points['scalar']
        expected = df(x)[0]

        h_opt, deriv = opti.auto_dx(f, x, method='central')

        assert np.abs(deriv[0, 0] - expected) < default_tolerances['high_accuracy']
        assert h_opt[0] > 0

    def test_projection_method_cubic(self, simple_cubic, evaluation_points, default_tolerances):
        """Test projection_method on cubic function"""
        f, df = simple_cubic
        x = evaluation_points['scalar']
        expected = df(x)[0]

        h_opt, deriv = opti.projection_method(f, x, method='central')

        assert np.abs(deriv[0, 0] - expected) < default_tolerances['high_accuracy']
        assert h_opt[0] > 0


class TestExponentialAccuracy:
    """Test accuracy for exponential function"""

    def test_auto_dx_exponential(self, exponential_function, evaluation_points, default_tolerances):
        """Test auto_dx on exponential function"""
        f, df = exponential_function
        x = evaluation_points['scalar']
        expected = df(x)[0]

        h_opt, deriv = opti.auto_dx(f, x, method='central')

        assert np.abs(deriv[0, 0] - expected) < default_tolerances['high_accuracy']
        assert h_opt[0] > 0

    def test_curtis_reid_exponential(self, exponential_function, evaluation_points, default_tolerances):
        """Test curtis_reid on exponential function"""
        f, df = exponential_function
        x = evaluation_points['scalar']
        expected = df(x)[0]

        h_opt, deriv = opti.curtis_reid(f, x)

        assert np.abs(deriv[0, 0] - expected) < default_tolerances['high_accuracy']
        assert h_opt[0] > 0


class TestTrigonometricAccuracy:
    """Test accuracy for trigonometric functions"""

    def test_auto_dx_sin(self, trig_function, evaluation_points, default_tolerances):
        """Test auto_dx on sin function"""
        f, df = trig_function
        x = evaluation_points['scalar']
        expected = df(x)[0]

        h_opt, deriv = opti.auto_dx(f, x, method='central')

        assert np.abs(deriv[0, 0] - expected) < default_tolerances['high_accuracy']
        assert h_opt[0] > 0

    def test_projection_method_sin(self, trig_function, evaluation_points, default_tolerances):
        """Test projection_method on sin function"""
        f, df = trig_function
        x = evaluation_points['scalar']
        expected = df(x)[0]

        h_opt, deriv = opti.projection_method(f, x, method='central')

        assert np.abs(deriv[0, 0] - expected) < default_tolerances['high_accuracy']
        assert h_opt[0] > 0


class TestMultivariateAccuracy:
    """Test accuracy for multivariate functions"""

    def test_auto_dx_multivariate(self, polynomial_multivariate, default_tolerances):
        """Test auto_dx on multivariate polynomial"""
        f, df = polynomial_multivariate
        x = np.array([1.0, 2.0, 3.0])
        expected = df(x)

        h_opt, deriv = opti.auto_dx(f, x, method='central')

        # Check each partial derivative
        for i in range(len(x)):
            assert np.abs(deriv[i, 0] - expected[i]) < default_tolerances['high_accuracy']
        assert np.all(h_opt > 0)

    def test_curtis_reid_multivariate(self, polynomial_multivariate, default_tolerances):
        """Test curtis_reid on multivariate polynomial"""
        f, df = polynomial_multivariate
        x = np.array([1.0, 2.0, 3.0])
        expected = df(x)

        h_opt, deriv = opti.curtis_reid(f, x)

        # Check each partial derivative
        for i in range(len(x)):
            assert np.abs(deriv[i, 0] - expected[i]) < default_tolerances['high_accuracy']
        assert np.all(h_opt > 0)

    def test_projection_method_multivariate(self, polynomial_multivariate, default_tolerances):
        """Test projection_method on multivariate polynomial"""
        f, df = polynomial_multivariate
        x = np.array([1.0, 2.0, 3.0])
        expected = df(x)

        h_opt, deriv = opti.projection_method(f, x, method='central')

        # Check each partial derivative
        for i in range(len(x)):
            assert np.abs(deriv[i, 0] - expected[i]) < default_tolerances['high_accuracy']
        assert np.all(h_opt > 0)


class TestDifferentEvaluationPoints:
    """Test accuracy at different evaluation points"""

    def test_negative_values(self, simple_cubic, evaluation_points, default_tolerances):
        """Test with negative evaluation point"""
        f, df = simple_cubic
        x = evaluation_points['negative']
        expected = df(x)[0]

        h_opt, deriv = opti.auto_dx(f, x, method='central')

        assert np.abs(deriv[0, 0] - expected) < default_tolerances['high_accuracy']
        assert h_opt[0] > 0

    def test_at_zero(self, exponential_function, evaluation_points, default_tolerances):
        """Test with x=0"""
        f, df = exponential_function
        x = evaluation_points['zero']
        expected = df(x)[0]

        h_opt, deriv = opti.auto_dx(f, x, method='central')

        assert np.abs(deriv[0, 0] - expected) < default_tolerances['high_accuracy']
        assert h_opt[0] > 0

    def test_large_values(self, simple_quadratic, evaluation_points, default_tolerances):
        """Test with large evaluation point"""
        f, df = simple_quadratic
        x = evaluation_points['large']
        expected = df(x)[0]

        # For quadratic functions, the initial step size needs to be fairly large for AutoDX
        h_opt, deriv = opti.auto_dx(f, x, method='central', eps=1e2)

        # For large values, use relative error
        relative_error = np.abs((deriv[0, 0] - expected) / expected)
        assert relative_error < default_tolerances['relative_tolerance']
        assert h_opt[0] > 0
