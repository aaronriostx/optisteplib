"""Test edge cases and error handling"""
import numpy as np
import pytest
import optistep as opti


class TestZeroInputs:
    """Test behavior with zero input values"""

    def test_auto_dx_zero_input(self):
        """Test auto_dx with x=0"""
        def f(x):
            return x[0]**2

        x = np.array([0.0])
        h_opt, deriv = opti.auto_dx(f, x)

        assert h_opt[0] > 0
        assert np.abs(deriv[0, 0] - 0.0) < 1e-6  # Derivative at x=0 should be 0

    def test_curtis_reid_zero_input(self):
        """Test curtis_reid with x=0"""
        def f(x):
            return x[0]**3

        x = np.array([0.0])
        h_opt, deriv = opti.curtis_reid(f, x)

        assert h_opt[0] > 0
        # Derivative of x^3 at x=0 is 0
        assert np.abs(deriv[0, 0]) < 1e-3

    def test_gill_murray_zero_input(self):
        """Test gill_murray with x=0"""
        def f(x):
            return x[0]**2

        x = np.array([0.0])
        h_opt, deriv = opti.gill_murray(f, x)

        assert h_opt[0] > 0

    def test_projection_method_zero_input(self):
        """Test projection_method with x=0"""
        def f(x):
            return x[0]**2

        x = np.array([0.0])
        h_opt, deriv = opti.projection_method(f, x)

        assert h_opt[0] > 0


class TestNegativeInputs:
    """Test behavior with negative input values"""

    def test_auto_dx_negative_input(self):
        """Test auto_dx with negative x"""
        def f(x):
            return x[0]**3

        x = np.array([-2.0])
        expected = 3 * (-2.0)**2  # Derivative is 3x^2

        h_opt, deriv = opti.auto_dx(f, x, method='central')

        assert h_opt[0] > 0
        assert np.abs(deriv[0, 0] - expected) < 1e-4

    def test_curtis_reid_negative_input(self):
        """Test curtis_reid with negative x"""
        def f(x):
            return x[0]**2

        x = np.array([-3.0])
        expected = 2 * (-3.0)  # Derivative is 2x

        h_opt, deriv = opti.curtis_reid(f, x)

        assert h_opt[0] > 0
        assert np.abs(deriv[0, 0] - expected) < 1e-4

    def test_projection_method_negative_input(self):
        """Test projection_method with negative x"""
        def f(x):
            return x[0]**4

        x = np.array([-1.5])
        expected = 4 * (-1.5)**3  # Derivative is 4x^3

        h_opt, deriv = opti.projection_method(f, x, method='central')

        assert h_opt[0] > 0
        assert np.abs(deriv[0, 0] - expected) < 1e-3


class TestVerySmallInputs:
    """Test behavior with very small input values"""

    def test_auto_dx_very_small_input(self):
        """Test auto_dx with very small x"""
        def f(x):
            return np.exp(x[0])

        x = np.array([1e-10])
        expected = np.exp(1e-10)  # Derivative of exp(x)

        h_opt, deriv = opti.auto_dx(f, x, method='central')

        assert h_opt[0] > 0
        # Use relative error for small values
        assert np.abs((deriv[0, 0] - expected) / expected) < 1e-2

    def test_curtis_reid_very_small_input(self):
        """Test curtis_reid with very small x"""
        def f(x):
            return x[0]**2

        x = np.array([1e-8])
        h_opt, deriv = opti.curtis_reid(f, x)

        assert h_opt[0] > 0


class TestLargeInputs:
    """Test behavior with large input values"""

    def test_auto_dx_large_input(self):
        """Test auto_dx with large x"""
        def f(x):
            return x[0]**2

        x = np.array([10.0])
        expected = 2 * 10.0  # Derivative is 2x

        h_opt, deriv = opti.auto_dx(f, x, method='central')

        assert h_opt[0] > 0
        # Use relative error for large values
        relative_error = np.abs((deriv[0, 0] - expected) / expected)
        assert relative_error < 1e-2

    def test_projection_method_large_input(self):
        """Test projection_method with large x"""
        def f(x):
            return x[0]**2

        x = np.array([10.0])
        expected = 2 * 10.0

        h_opt, deriv = opti.projection_method(f, x, method='central')

        assert h_opt[0] > 0
        relative_error = np.abs((deriv[0, 0] - expected) / expected)
        assert relative_error < 1e-2


class TestConstantFunction:
    """Test behavior with constant functions"""

    def test_auto_dx_constant_function(self):
        """Test auto_dx with constant function"""
        def f(x):
            return 5.0

        x = np.array([1.0])
        h_opt, deriv = opti.auto_dx(f, x, method='central')

        assert h_opt[0] > 0
        # Derivative of constant should be very close to 0
        assert np.abs(deriv[0, 0]) < 1e-6

    def test_curtis_reid_constant_function(self):
        """Test curtis_reid with constant function"""
        def f(x):
            return 10.0

        x = np.array([2.0])
        h_opt, deriv = opti.curtis_reid(f, x)

        assert h_opt[0] > 0
        # Derivative should be close to 0
        assert np.abs(deriv[0, 0]) < 1e-6


class TestLinearFunction:
    """Test behavior with linear functions"""

    def test_auto_dx_linear_function(self):
        """Test auto_dx with linear function"""
        def f(x):
            return 3.0 * x[0] + 5.0

        x = np.array([1.0])
        expected = 3.0  # Derivative is constant slope

        h_opt, deriv = opti.auto_dx(f, x, method='central')

        assert h_opt[0] > 0
        assert np.abs(deriv[0, 0] - expected) < 1e-8

    def test_projection_method_linear_function(self):
        """Test projection_method with linear function"""
        def f(x):
            return -2.0 * x[0] + 10.0

        x = np.array([5.0])
        expected = -2.0

        h_opt, deriv = opti.projection_method(f, x, method='central')

        assert h_opt[0] > 0
        assert np.abs(deriv[0, 0] - expected) < 1e-8


class TestMultivariateEdgeCases:
    """Test edge cases for multivariate functions"""

    def test_mixed_zero_nonzero_inputs(self):
        """Test with some zero and some non-zero inputs"""
        def f(x):
            return x[0]**2 + x[1]**2 + x[2]**2

        x = np.array([0.0, 1.0, 2.0])
        expected = np.array([0.0, 2.0, 4.0])  # Derivatives are 2*x

        h_opt, deriv = opti.auto_dx(f, x, method='central')

        assert np.all(h_opt > 0)
        for i in range(len(x)):
            assert np.abs(deriv[i, 0] - expected[i]) < 1e-4

    def test_mixed_positive_negative_inputs(self):
        """Test with mixed positive and negative inputs"""
        def f(x):
            return x[0]**2 + x[1]**3 + x[2]**4

        x = np.array([2.0, -1.0, -0.5])

        h_opt, deriv = opti.projection_method(f, x, method='central')

        assert np.all(h_opt > 0)
        assert deriv.shape == (3, 1)


class TestSingleVariableMultipleOutputs:
    """Test single input variable with multiple outputs"""

    def test_auto_dx_multi_output(self):
        """Test auto_dx with multiple outputs"""
        def f(x):
            return np.array([x[0]**2, x[0]**3, np.sin(x[0])])

        x = np.array([1.0])

        h_opt, deriv = opti.auto_dx(f, x, method='central')

        assert h_opt.shape == (1,)
        assert deriv.shape == (1, 3)
        assert h_opt[0] > 0

    def test_curtis_reid_multi_output(self):
        """Test curtis_reid with multiple outputs"""
        def f(x):
            return np.array([x[0], x[0]**2, x[0]**3])

        x = np.array([2.0])

        h_opt, deriv = opti.curtis_reid(f, x)

        assert h_opt.shape == (1,)
        assert deriv.shape == (1, 3)
        assert h_opt[0] > 0


class TestErrorHandling:
    """Test error handling for invalid inputs"""

    def test_insufficient_max_function_calls(self):
        """Test that insufficient max_function_calls raises error"""
        def f(x):
            return x[0]**2

        x = np.array([1.0, 2.0, 3.0])

        # Should raise ValueError when max_function_calls is too low
        with pytest.raises(ValueError, match="Max function calls is less than the required minimum"):
            opti.auto_dx(f, x, max_function_calls=5)

    def test_invalid_method(self):
        """Test that invalid method raises error"""
        def f(x):
            return x[0]**2

        x = np.array([1.0])

        # Should raise ValueError for invalid method
        with pytest.raises(ValueError):
            opti.auto_dx(f, x, method='invalid_method')


class TestNumericalStability:
    """Test numerical stability across different scenarios"""

    def test_repeated_evaluations(self):
        """Test that repeated evaluations give consistent results"""
        def f(x):
            return np.sin(x[0]) * np.exp(x[0])

        x = np.array([1.0])

        # Run multiple times
        results = []
        for _ in range(3):
            h_opt, deriv = opti.auto_dx(f, x, method='central')
            results.append(deriv[0, 0])

        # All results should be very close
        assert np.std(results) < 1e-10

    def test_scale_invariance(self):
        """Test that scaling x appropriately scales the step size"""
        def f(x):
            return x[0]**2

        x1 = np.array([1.0])
        x2 = np.array([10.0])

        h_opt1, deriv1 = opti.auto_dx(f, x1, method='central')
        h_opt2, deriv2 = opti.auto_dx(f, x2, method='central')

        # Step sizes should be different for different scales
        assert h_opt1[0] != h_opt2[0]

        # But derivatives should be correct for each scale
        assert np.abs(deriv1[0, 0] - 2*1.0) < 1e-4
        assert np.abs(deriv2[0, 0] - 2*10.0) < 1e-2


class TestBoundaryConditions:
    """Test boundary conditions and special cases"""

    def test_all_perturbations_disabled(self):
        """Test with all perturbation flags set to 0"""
        def f(x):
            return x[0]**2 + x[1]**2

        x = np.array([1.0, 2.0])
        perturbation_flags = np.array([0, 0])

        h_opt, deriv = opti.auto_dx(f, x, perturbation_flags=perturbation_flags)

        # All step sizes should be 0
        assert np.all(h_opt == 0)
        # All derivatives should be 0
        assert np.all(deriv == 0)

    def test_single_iteration_limit(self):
        """Test with max_iters=1"""
        def f(x):
            return x[0]**2

        x = np.array([1.0])

        h_opt, deriv = opti.auto_dx(f, x, max_iters=1, max_function_calls=100)

        # Should still return valid results even with limited iterations
        assert h_opt[0] > 0
        assert deriv[0, 0] > 0
