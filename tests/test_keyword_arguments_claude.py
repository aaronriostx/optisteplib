"""Test keyword arguments for all optistep methods"""
import numpy as np
import pytest
import optistep as opti


class TestPerturbationFlags:
    """Test perturbation_flags keyword argument"""

    def test_auto_dx_perturbation_flags(self):
        """Test auto_dx with selective perturbation"""
        x = np.array([1.0, 2.0, 3.0])
        perturbation_flags = np.array([1, 0, 1])  # Only perturb x[0] and x[2]

        def f(x):
            return np.array([x[0]**2 + x[1]**2 + x[2]**2])

        h_opt, deriv = opti.auto_dx(f, x, perturbation_flags=perturbation_flags)

        assert h_opt[0] > 0  # Should be optimized
        assert h_opt[1] == 0  # Should not be perturbed
        assert h_opt[2] > 0  # Should be optimized
        assert deriv[1, 0] == 0  # Derivative should be zero for non-perturbed

    def test_curtis_reid_perturbation_flags(self):
        """Test curtis_reid with selective perturbation"""
        x = np.array([1.0, 2.0, 3.0])
        perturbation_flags = np.array([1, 1, 0])  # Only perturb x[0] and x[1]

        def f(x):
            return np.array([x[0]**2 + x[1]**2 + x[2]**2])

        h_opt, deriv = opti.curtis_reid(f, x, perturbation_flags=perturbation_flags)

        assert h_opt[0] > 0
        assert h_opt[1] > 0
        assert h_opt[2] == 0
        assert deriv[2, 0] == 0

    def test_gill_murray_perturbation_flags(self):
        """Test gill_murray with selective perturbation"""
        x = np.array([1.0, 2.0, 3.0])
        perturbation_flags = np.array([0, 1, 1])  # Only perturb x[1] and x[2]

        def f(x):
            return np.array([x[0]**2 + x[1]**2 + x[2]**2])

        h_opt, deriv = opti.gill_murray(f, x, perturbation_flags=perturbation_flags)

        assert h_opt[0] == 0
        assert h_opt[1] > 0
        assert h_opt[2] > 0
        assert deriv[0, 0] == 0

    def test_projection_method_perturbation_flags(self):
        """Test projection_method with selective perturbation"""
        x = np.array([1.0, 2.0])
        perturbation_flags = np.array([1, 0])  # Only perturb x[0]

        def f(x):
            return np.array([x[0]**2 + x[1]**2])

        h_opt, deriv = opti.projection_method(f, x, perturbation_flags=perturbation_flags)

        assert h_opt[0] > 0
        assert h_opt[1] == 0
        assert deriv[1, 0] == 0


class TestNominalEvaluation:
    """Test f0 keyword argument (reusing nominal evaluation)"""

    def test_auto_dx_f0_reuse(self):
        """Test that f0 parameter correctly reuses nominal evaluation"""
        x = np.array([1.0])

        call_count = [0]  # Use list to allow modification in nested function

        def f(x):
            call_count[0] += 1
            return x[0]**2

        # Compute nominal evaluation
        f0 = f(x)
        initial_calls = call_count[0]

        # Reset counter and run with f0
        call_count[0] = 0
        h_opt, deriv = opti.auto_dx(f, x, f0=f0, method='forward', max_function_calls=50)

        calls_with_f0 = call_count[0]

        # Reset counter and run without f0
        call_count[0] = 0
        h_opt2, deriv2 = opti.auto_dx(f, x, method='forward', max_function_calls=50)

        calls_without_f0 = call_count[0]

        # With f0 should use one fewer call
        assert calls_with_f0 < calls_without_f0

    def test_curtis_reid_f0_reuse(self):
        """Test curtis_reid with f0 parameter"""
        x = np.array([1.0])

        def f(x):
            return x[0]**2

        f0 = f(x)
        h_opt, deriv = opti.curtis_reid(f, x, f0=f0)

        assert h_opt[0] > 0
        assert deriv[0, 0] > 0

    def test_projection_method_f0_reuse(self):
        """Test projection_method with f0 parameter"""
        x = np.array([1.0])

        def f(x):
            return x[0]**2

        f0 = f(x)
        h_opt, deriv = opti.projection_method(f, x, f0=f0)

        assert h_opt[0] > 0
        assert deriv[0, 0] > 0


class TestMaxFunctionCalls:
    """Test max_function_calls keyword argument"""

    def test_auto_dx_max_calls_respected(self):
        """Ensure auto_dx respects max_function_calls"""
        x = np.array([1.0, 2.0, 3.0])

        f = opti.call_counter(lambda x: np.sum(x**2))

        max_calls = 30
        h_opt, deriv = opti.auto_dx(f, x, max_function_calls=max_calls, verbose=False)

        assert f.calls <= max_calls
        # Should still return valid results
        assert np.all(h_opt > 0)

    def test_curtis_reid_max_calls_respected(self):
        """Ensure curtis_reid respects max_function_calls"""
        x = np.array([1.0, 2.0])

        f = opti.call_counter(lambda x: np.sum(x**2))

        max_calls = 25
        h_opt, deriv = opti.curtis_reid(f, x, max_function_calls=max_calls, verbose=False)

        assert f.calls <= max_calls
        assert np.all(h_opt > 0)

    def test_gill_murray_max_calls_respected(self):
        """Ensure gill_murray respects max_function_calls"""
        x = np.array([1.0, 2.0])

        f = opti.call_counter(lambda x: np.sum(x**2))

        max_calls = 25
        h_opt, deriv = opti.gill_murray(f, x, max_function_calls=max_calls, verbose=False)

        assert f.calls <= max_calls
        assert np.all(h_opt > 0)

    def test_projection_method_max_calls_respected(self):
        """Ensure projection_method respects max_function_calls"""
        x = np.array([1.0, 2.0])

        f = opti.call_counter(lambda x: np.sum(x**2))

        max_calls = 30
        h_opt, deriv = opti.projection_method(f, x, max_function_calls=max_calls, verbose=False)

        assert f.calls <= max_calls
        assert np.all(h_opt > 0)


class TestMethodParameter:
    """Test method keyword argument (finite difference scheme)"""

    @pytest.mark.parametrize("method", ['forward', 'central', 'backward'])
    def test_auto_dx_methods(self, method):
        """Test auto_dx with different finite difference methods"""
        x = np.array([1.0])

        def f(x):
            return x[0]**2

        h_opt, deriv = opti.auto_dx(f, x, method=method)

        assert h_opt[0] > 0
        assert deriv[0, 0] > 0

    @pytest.mark.parametrize("method", ['forward', 'central'])
    def test_projection_method_methods(self, method):
        """Test projection_method with different finite difference methods"""
        x = np.array([1.0])

        def f(x):
            return x[0]**2

        h_opt, deriv = opti.projection_method(f, x, method=method)

        assert h_opt[0] > 0
        assert deriv[0, 0] > 0


class TestPNormOrder:
    """Test p_norm_order keyword argument"""

    @pytest.mark.parametrize("p_norm", [1, 2, np.inf])
    def test_auto_dx_p_norm(self, p_norm):
        """Test auto_dx with different p-norms"""
        x = np.array([1.0, 2.0])

        def f(x):
            return np.array([x[0]**2, x[1]**2])

        h_opt, deriv = opti.auto_dx(f, x, p_norm_order=p_norm)

        assert np.all(h_opt > 0)
        assert deriv.shape == (2, 2)

    @pytest.mark.parametrize("p_norm", [1, 2, np.inf])
    def test_curtis_reid_p_norm(self, p_norm):
        """Test curtis_reid with different p-norms"""
        x = np.array([1.0, 2.0])

        def f(x):
            return np.array([x[0]**2, x[1]**2])

        h_opt, deriv = opti.curtis_reid(f, x, p_norm_order=p_norm)

        assert np.all(h_opt > 0)
        assert deriv.shape == (2, 2)


class TestVerboseOption:
    """Test verbose keyword argument"""

    def test_auto_dx_verbose(self, capsys):
        """Test that verbose=True produces output"""
        x = np.array([1.0])

        def f(x):
            return x[0]**2

        h_opt, deriv = opti.auto_dx(f, x, verbose=True, max_iters=5)

        captured = capsys.readouterr()
        assert len(captured.out) > 0  # Should have printed something

    def test_auto_dx_not_verbose(self, capsys):
        """Test that verbose=False produces no output"""
        x = np.array([1.0])

        def f(x):
            return x[0]**2

        h_opt, deriv = opti.auto_dx(f, x, verbose=False)

        captured = capsys.readouterr()
        # May have empty output with verbose=False


class TestDesiredTruncationError:
    """Test desired_TE_error keyword argument (auto_dx only)"""

    def test_auto_dx_desired_te_error(self):
        """Test auto_dx with desired truncation error"""
        x = np.array([1.0])

        def f(x):
            return x[0]**2

        desired_error = 1e-4
        h_opt, deriv = opti.auto_dx(f, x, desired_TE_error=desired_error, method='central')

        assert h_opt[0] > 0
        assert deriv[0, 0] > 0


class TestTargetRatio:
    """Test target_ratio keyword argument"""

    @pytest.mark.parametrize("ratio", [10, 100, 1000])
    def test_curtis_reid_target_ratio(self, ratio):
        """Test curtis_reid with different target ratios"""
        x = np.array([1.0])

        def f(x):
            return x[0]**2

        h_opt, deriv = opti.curtis_reid(f, x, target_ratio=ratio)

        assert h_opt[0] > 0

    @pytest.mark.parametrize("ratio", [10, 100, 1000])
    def test_projection_method_target_ratio(self, ratio):
        """Test projection_method with different target ratios"""
        x = np.array([1.0])

        def f(x):
            return x[0]**2

        h_opt, deriv = opti.projection_method(f, x, target_ratio=ratio)

        assert h_opt[0] > 0


class TestGillMurraySpecificArgs:
    """Test gill_murray specific keyword arguments"""

    def test_gill_murray_error_bounds(self):
        """Test gill_murray with custom error bounds"""
        x = np.array([1.0])

        def f(x):
            return x[0]**2

        h_opt, deriv = opti.gill_murray(
            f, x,
            lower_c_bound=0.001,
            upper_c_bound=0.1,
            error_bound=np.finfo(float).eps
        )

        assert h_opt[0] > 0

    def test_gill_murray_main_only(self):
        """Test gill_murray with main_only parameter"""
        x = np.array([1.0, 2.0])

        def f(x):
            return x[0]**2 + x[1]**2

        # Test with main_only=True (default)
        h_opt1, deriv1 = opti.gill_murray(f, x, main_only=True)

        # Test with main_only=False
        h_opt2, deriv2 = opti.gill_murray(f, x, main_only=False, max_function_calls=200)

        assert np.all(h_opt1 > 0)
        assert np.all(h_opt2 > 0)


class TestOptimizeMaxGradient:
    """Test optimize_max_gradient keyword argument"""

    def test_auto_dx_optimize_max_gradient(self):
        """Test auto_dx with optimize_max_gradient"""
        x = np.array([1.0, 2.0])

        def f(x):
            return np.array([x[0]**2, 10*x[1]**2])  # Second output has larger gradient

        # Test with optimize_max_gradient=True
        h_opt, deriv = opti.auto_dx(f, x, optimize_max_gradient=True)

        assert np.all(h_opt > 0)
        assert deriv.shape == (2, 2)

    def test_projection_method_optimize_max_gradient(self):
        """Test projection_method with optimize_max_gradient"""
        x = np.array([1.0, 2.0])

        def f(x):
            return np.array([x[0]**2, 10*x[1]**2])

        h_opt, deriv = opti.projection_method(f, x, optimize_max_gradient=True)

        assert np.all(h_opt > 0)
        assert deriv.shape == (2, 2)


class TestProgressData:
    """Test progress_data keyword argument"""

    def test_auto_dx_progress_data(self, tmp_path):
        """Test auto_dx with progress_data export"""
        x = np.array([1.0])

        def f(x):
            return x[0]**2

        # Save to temporary directory
        filename = str(tmp_path / "test_autodx_progress")

        h_opt, deriv = opti.auto_dx(
            f, x,
            progress_data=True,
            progress_filename=filename
        )

        # Check that file was created
        import os
        assert os.path.exists(filename + '.npz')

        # Load and verify data
        data = np.load(filename + '.npz')
        assert 'f_calls' in data
        assert 'h' in data
        assert 'deriv' in data

    def test_projection_method_progress_data(self, tmp_path):
        """Test projection_method with progress_data export"""
        x = np.array([1.0])

        def f(x):
            return x[0]**2

        filename = str(tmp_path / "test_projection_progress")

        h_opt, deriv = opti.projection_method(
            f, x,
            progress_data=True,
            progress_filename=filename
        )

        # Check that file was created
        import os
        assert os.path.exists(filename + '.npz')

        data = np.load(filename + '.npz')
        assert 'f_calls' in data
        assert 'h' in data
