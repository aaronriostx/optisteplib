"""Test comparisons between different optistep methods"""
import numpy as np
import pytest
import optistep as opti


class TestMethodConsistency:
    """Test that different methods give consistent results"""

    def test_all_methods_quadratic(self):
        """All methods should give similar derivatives for quadratic function"""
        def f(x):
            return x[0]**2

        x = np.array([1.0])
        expected = 2.0  # Analytical derivative

        _, deriv_cr = opti.curtis_reid(f, x)
        _, deriv_gm = opti.gill_murray(f, x)
        _, deriv_adx = opti.auto_dx(f, x, method='central')
        _, deriv_proj = opti.projection_method(f, x, method='central')

        # All should be close to the expected value
        assert np.abs(deriv_cr[0, 0] - expected) < 1e-3
        assert np.abs(deriv_gm[0, 0] - expected) < 1e-3
        assert np.abs(deriv_adx[0, 0] - expected) < 1e-3
        assert np.abs(deriv_proj[0, 0] - expected) < 1e-3

        # Methods should be within 1% of each other
        derivs = [deriv_cr[0, 0], deriv_gm[0, 0], deriv_adx[0, 0], deriv_proj[0, 0]]
        mean_deriv = np.mean(derivs)

        for d in derivs:
            relative_error = np.abs(d - mean_deriv) / mean_deriv
            assert relative_error < 0.01

    def test_all_methods_sin(self):
        """All methods should give similar derivatives for sin function"""
        def f(x):
            return np.sin(x[0])

        x = np.array([1.0])
        expected = np.cos(1.0)  # Analytical derivative

        _, deriv_cr = opti.curtis_reid(f, x)
        _, deriv_gm = opti.gill_murray(f, x)
        _, deriv_adx = opti.auto_dx(f, x, method='central')
        _, deriv_proj = opti.projection_method(f, x, method='central')

        # All should be close to the expected value
        tolerance = 1e-3
        assert np.abs(deriv_cr[0, 0] - expected) < tolerance
        assert np.abs(deriv_gm[0, 0] - expected) < tolerance
        assert np.abs(deriv_adx[0, 0] - expected) < tolerance
        assert np.abs(deriv_proj[0, 0] - expected) < tolerance

    def test_all_methods_exponential(self):
        """All methods should give similar derivatives for exponential function"""
        def f(x):
            return np.exp(x[0])

        x = np.array([1.0])
        expected = np.exp(1.0)  # Analytical derivative

        _, deriv_cr = opti.curtis_reid(f, x)
        _, deriv_gm = opti.gill_murray(f, x)
        _, deriv_adx = opti.auto_dx(f, x, method='central')
        _, deriv_proj = opti.projection_method(f, x, method='central')

        # All should be close to the expected value
        tolerance = 1e-3
        assert np.abs(deriv_cr[0, 0] - expected) < tolerance
        assert np.abs(deriv_gm[0, 0] - expected) < tolerance
        assert np.abs(deriv_adx[0, 0] - expected) < tolerance
        assert np.abs(deriv_proj[0, 0] - expected) < tolerance


class TestMethodConsistencyMultivariate:
    """Test consistency for multivariate functions"""

    def test_all_methods_multivariate(self):
        """Test all methods on multivariate function"""
        def f(x):
            return x[0]**2 + x[1]**2 + x[2]**2

        x = np.array([1.0, 2.0, 3.0])
        expected = np.array([2.0, 4.0, 6.0])  # Analytical derivatives

        _, deriv_cr = opti.curtis_reid(f, x)
        _, deriv_gm = opti.gill_murray(f, x) # This one fails since the 2nd derivative ~0
        _, deriv_adx = opti.auto_dx(f, x, method='central', eps=1e2)
        _, deriv_proj = opti.projection_method(f, x, method='central')

        tolerance = 1e-3

        # Check each method against analytical solution
        for i in range(len(x)):
            assert np.abs(deriv_cr[i, 0] - expected[i]) < tolerance
            assert np.abs(deriv_gm[i, 0] - expected[i]) < tolerance
            assert np.abs(deriv_adx[i, 0] - expected[i]) < tolerance
            assert np.abs(deriv_proj[i, 0] - expected[i]) < tolerance


class TestCentralVsForwardDifferences:
    """Compare central vs forward difference methods"""

    def test_auto_dx_central_vs_forward(self):
        """Compare auto_dx central vs forward differences"""
        def f(x):
            return x[0]**3

        x = np.array([2.0])
        expected = 3 * 2.0**2  # Derivative is 3x^2

        h_opt_central, deriv_central = opti.auto_dx(f, x, method='central')
        h_opt_forward, deriv_forward = opti.auto_dx(f, x, method='forward')

        # Central differences should be more accurate
        error_central = np.abs(deriv_central[0, 0] - expected)
        error_forward = np.abs(deriv_forward[0, 0] - expected)

        assert error_central < error_forward or error_central < 1e-6

    def test_projection_method_central_vs_forward(self):
        """Compare projection_method central vs forward differences"""
        def f(x):
            return np.sin(x[0])

        x = np.array([1.0])
        expected = np.cos(1.0)

        h_opt_central, deriv_central = opti.projection_method(f, x, method='central')
        h_opt_forward, deriv_forward = opti.projection_method(f, x, method='forward')

        # Both should give reasonable results
        assert np.abs(deriv_central[0, 0] - expected) < 1e-3
        assert np.abs(deriv_forward[0, 0] - expected) < 1e-2


class TestFunctionCallEfficiency:
    """Compare function call efficiency between methods"""

    def test_compare_function_calls_single_var(self):
        """Compare function call counts for single variable"""
        f_cr = opti.call_counter(lambda x: x[0]**2)
        f_gm = opti.call_counter(lambda x: x[0]**2)
        f_adx = opti.call_counter(lambda x: x[0]**2)
        f_proj = opti.call_counter(lambda x: x[0]**2)

        x = np.array([1.0])

        opti.curtis_reid(f_cr, x)
        opti.gill_murray(f_gm, x)
        opti.auto_dx(f_adx, x)
        opti.projection_method(f_proj, x)

        # All methods should use reasonable number of calls
        assert f_cr.calls < 100
        assert f_gm.calls < 100
        assert f_adx.calls < 100
        assert f_proj.calls < 100

    def test_compare_function_calls_multi_var(self):
        """Compare function call counts for multiple variables"""
        f_cr = opti.call_counter(lambda x: np.sum(x**2))
        f_gm = opti.call_counter(lambda x: np.sum(x**2))
        f_adx = opti.call_counter(lambda x: np.sum(x**2))
        f_proj = opti.call_counter(lambda x: np.sum(x**2))

        x = np.array([1.0, 2.0, 3.0])

        opti.curtis_reid(f_cr, x)
        opti.gill_murray(f_gm, x)
        opti.auto_dx(f_adx, x)
        opti.projection_method(f_proj, x)

        # With 3 variables, methods should still be reasonably efficient
        assert f_cr.calls < 200
        assert f_gm.calls < 200
        assert f_adx.calls < 200
        assert f_proj.calls < 200


class TestStepSizeComparison:
    """Compare optimal step sizes between methods"""

    def test_step_sizes_same_order_of_magnitude(self):
        """Step sizes from different methods should be similar order of magnitude"""
        def f(x):
            return x[0]**2

        x = np.array([1.1])

        h_cr, _ = opti.curtis_reid(f, x)
        h_gm, _ = opti.gill_murray(f, x)
        h_adx, _ = opti.auto_dx(f, x, method='central', eps=1e2)
        h_proj, _ = opti.projection_method(f, x, method='central')

        step_sizes = [h_cr[0], h_gm[0], h_adx[0], h_proj[0]]

        # All step sizes should be positive
        assert all(h > 0 for h in step_sizes)

        # Check they're within a few orders of magnitude
        max_step = max(step_sizes)
        min_step = min(step_sizes)

        # Ratio should not be more than 1000 (3 orders of magnitude)
        assert max_step / min_step < 1000


class TestRobustnessComparison:
    """Compare robustness of methods to different scenarios"""

    def test_methods_with_noisy_function(self):
        """Test methods with function that has some numerical noise"""
        np.random.seed(42)

        def f(x):
            # Add small noise to simulate numerical error
            return x[0]**2 + np.random.randn() * 1e-10

        x = np.array([1.0])

        # All methods should handle this gracefully
        h_cr, deriv_cr = opti.curtis_reid(f, x)
        h_gm, deriv_gm = opti.gill_murray(f, x)
        h_adx, deriv_adx = opti.auto_dx(f, x)
        h_proj, deriv_proj = opti.projection_method(f, x, TE_tol=0.1)

        # All should return positive step sizes
        assert h_cr[0] > 0
        assert h_gm[0] > 0
        assert h_adx[0] > 0
        assert h_proj[0] > 0

        # Derivatives should be close to 2.0 despite noise
        expected = 2.0
        tolerance = 1e-2

        assert np.abs(deriv_cr[0, 0] - expected) < tolerance
        assert np.abs(deriv_gm[0, 0] - expected) < tolerance
        assert np.abs(deriv_adx[0, 0] - expected) < tolerance
        assert np.abs(deriv_proj[0, 0] - expected) < tolerance


class TestMethodSpecificAdvantages:
    """Test scenarios where specific methods might have advantages"""

    def test_curtis_reid_with_target_ratio(self):
        """Test Curtis-Reid's target ratio parameter"""
        def f(x):
            return x[0]**2

        x = np.array([1.0])

        # Test different target ratios
        h1, deriv1 = opti.curtis_reid(f, x, target_ratio=10)
        h2, deriv2 = opti.curtis_reid(f, x, target_ratio=1000)

        # Both should give valid results
        assert h1[0] > 0
        assert h2[0] > 0

        # Derivatives should both be close to analytical value
        expected = 2.0
        assert np.abs(deriv1[0, 0] - expected) < 1e-2
        assert np.abs(deriv2[0, 0] - expected) < 1e-2

    def test_auto_dx_desired_error(self):
        """Test auto_dx with desired truncation error"""
        def f(x):
            return x[0]**2

        x = np.array([1.0])

        # Test with desired error
        h, deriv = opti.auto_dx(f, x, desired_TE_error=1e-4)

        assert h[0] > 0
        expected = 2.0
        assert np.abs(deriv[0, 0] - expected) < 1e-2


class TestConsistencyWithOptions:
    """Test that methods give consistent results with various options"""

    def test_p_norm_consistency(self):
        """Test that different p-norms give similar results for simple functions"""
        def f(x):
            return np.array([x[0]**2, x[1]**2])

        x = np.array([1.0, 2.0])

        _, deriv_l1 = opti.auto_dx(f, x, p_norm_order=1)
        _, deriv_l2 = opti.auto_dx(f, x, p_norm_order=2)
        _, deriv_linf = opti.auto_dx(f, x, p_norm_order=np.inf)

        # All should give similar derivatives
        expected = np.array([[2.0, 0.0], [0.0, 4.0]])  # Jacobian

        tolerance = 1e-2
        for i in range(2):
            assert np.abs(deriv_l1[i, i] - expected[i, i]) < tolerance
            assert np.abs(deriv_l2[i, i] - expected[i, i]) < tolerance
            assert np.abs(deriv_linf[i, i] - expected[i, i]) < tolerance
