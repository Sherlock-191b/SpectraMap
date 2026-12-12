# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Multistart fit, peak result assembly, curvature and residual seed detection (1D multi-peak fitter)."""

import numpy as np
import pytest

from spectramap.analysis import one_d_peak_fitting as module
from spectramap.analysis.one_d_peak_fitting import (
    _average_x_step,
    _combined_model_function,
    _derivative_candidates,
    _multistart_curve_fit,
    _peak_area,
    _peak_results,
    _residual_candidates,
    derivative_seed_centers,
)


def gaussians(x, *peaks, width=3.0):
    return sum(height * np.exp(-(((x - centre) / width) ** 2)) for centre, height in peaks)


class TestAverageXStep:
    @pytest.mark.parametrize("x, expected", [
        ([0.0, 1.0, 2.0, 4.0], 1.0),
        ([4.0, 2.0, 1.0, 0.0], 1.0),
        ([0.0, 1.0, np.nan, 3.0], 1.0),
        ([5.0, 5.0, 5.0], 1.0),
        ([7.0], 1.0),
        ([0.0, 0.5, 1.0, 1.5], 0.5),
    ])
    def test_a_robust_positive_spacing(self, x, expected):
        assert _average_x_step(np.array(x)) == expected


class TestMultistartCurveFit:
    x = np.linspace(0.0, 100.0, 401)
    true = (40.0, 5.0, 8.0)

    def setup_data(self):
        model = _combined_model_function("Gaussian", "None", 1)
        y = model(self.x, *self.true)
        initial = np.array([38.0, 4.0, 10.0])
        lower = np.array([0.0, 0.0, 0.5])
        upper = np.array([100.0, 50.0, 60.0])
        return model, y, initial, lower, upper

    def run(self, **options):
        model, y, initial, lower, upper = self.setup_data()
        return _multistart_curve_fit(options.pop("model", model), self.x, options.pop("y", y), initial, lower, upper, 1, "Gaussian", "None", **options)

    def test_the_best_solution_is_found_with_all_parameters_free(self):
        parameters, covariance = self.run()

        assert parameters == pytest.approx(self.true, rel=1e-3) and covariance.shape == (3, 3)

    def test_seed_centre_sets_of_any_length_are_tolerated(self):
        parameters, _ = self.run(seed_center_sets=[[40.0], [41.0, 50.0], [42.0], [39.0]])

        assert parameters == pytest.approx(self.true, rel=1e-3)

    def test_a_supplied_jacobian_is_used_for_the_free_parameters(self):
        model, y, *_ = self.setup_data()
        calls = []

        def jacobian(x, *parameters):
            calls.append(parameters)
            step = 1e-6
            columns = []
            for index in range(len(parameters)):
                shifted = list(parameters)
                shifted[index] += step
                columns.append((model(x, *shifted) - model(x, *parameters)) / step)
            return np.column_stack(columns)

        parameters, _ = self.run(jacobian=jacobian)

        assert calls and parameters == pytest.approx(self.true, rel=1e-3)

    def test_fixed_parameters_keep_their_value_and_have_no_uncertainty(self):
        parameters, covariance = self.run(free_mask=np.array([False, True, True]))

        assert parameters[0] == 38.0 and not covariance[0].any() and not covariance[:, 0].any()

    def test_nothing_free_returns_the_start_unchanged(self):
        parameters, covariance = self.run(free_mask=np.zeros(3, dtype=bool))

        assert parameters.tolist() == [38.0, 4.0, 10.0] and not covariance.any()

    def test_a_model_that_always_fails_raises_a_clear_error(self):
        def broken(x, *parameters):
            raise ValueError("model failure")

        with pytest.raises(RuntimeError, match="All multistart optimization attempts failed"):
            self.run(model=broken)

    def test_solutions_with_a_non_finite_residual_are_rejected(self, monkeypatch):
        monkeypatch.setattr(module, "curve_fit", lambda f, x, y, **kw: (kw["p0"], np.eye(kw["p0"].size)))

        with pytest.raises(RuntimeError, match="All multistart optimization attempts failed"):
            self.run(model=lambda x, *parameters: np.full_like(x, np.nan))


class TestPeakResults:
    def test_values_errors_and_fixed_flags(self):
        parameters = [40.0, 5.0, 8.0, 70.0, -2.0, -6.0]
        covariance = np.diag([1.0, 4.0, 9.0, 16.0, 25.0, 36.0])

        results = _peak_results(parameters, covariance, "Gaussian", 2, np.array([True, True, False, True, False, True]))

        first, second = results
        assert (first.peak_number, first.center, first.height, first.fwhm) == (1, 40.0, 5.0, 8.0)
        assert (first.center_error, first.height_error, first.fwhm_error) == (1.0, 2.0, 3.0)
        assert first.area == pytest.approx(_peak_area(5.0, 8.0, "Gaussian")) and first.polarity == 1
        assert (first.fixed_center, first.fixed_height, first.fixed_fwhm, first.fixed_mixing) == (False, False, True, False)
        assert (second.peak_number, second.fwhm, second.polarity) == (2, 6.0, -1)
        assert (second.fixed_height, second.mixing, second.mixing_error) == (True, None, None)

    def test_without_a_covariance_there_are_no_uncertainties(self):
        result = _peak_results([40.0, 5.0, 8.0], None, "Gaussian", 1)[0]

        assert (result.center_error, result.height_error, result.fwhm_error, result.area_error) == (None, None, None, None)

    def test_a_covariance_gives_an_area_uncertainty(self):
        result = _peak_results([40.0, 5.0, 8.0], np.diag([1.0, 4.0, 9.0]), "Gaussian", 1)[0]

        assert isinstance(result.area_error, float) and result.area_error >= 0.0

    def test_an_area_uncertainty_that_cannot_be_calculated_is_left_out(self, monkeypatch):
        def refuse(*args, **kwargs):
            raise ValueError("undefined")

        monkeypatch.setattr(module, "peak_area_error", refuse)

        result = _peak_results([40.0, 5.0, 8.0], np.diag([1.0, 4.0, 9.0]), "Gaussian", 1)[0]

        assert result.area_error is None and result.height_error == 2.0

    def test_pseudo_voigt_peaks_carry_their_mixing(self):
        parameters = [40.0, 5.0, 8.0, 0.3]

        result = _peak_results(parameters, np.diag([1.0, 4.0, 9.0, 0.04]), "Pseudo-Voigt", 1, np.array([True, True, True, False]))[0]

        assert result.mixing == pytest.approx(0.3) and result.mixing_error == pytest.approx(0.2) and result.fixed_mixing is True


class TestDerivativeSeeds:
    x = np.linspace(0.0, 100.0, 600)

    def noisy(self, y):
        return y + np.random.default_rng(0).normal(0.0, 0.002, y.size)

    def test_the_curvature_maximum_of_a_peak_is_a_candidate(self):
        candidates = _derivative_candidates(self.x, self.noisy(gaussians(self.x, (50.0, 1.0))), [])

        assert len(candidates) == 1 and candidates[0][1] == pytest.approx(50.0, abs=0.5) and candidates[0][0] > 0.0

    def test_candidates_near_known_centres_are_dropped(self):
        y = self.noisy(gaussians(self.x, (50.0, 1.0)))

        assert _derivative_candidates(self.x, y, [51.0, None, np.nan]) == []

    def test_the_sharper_peak_ranks_first_and_the_list_can_be_limited(self):
        y = self.noisy(gaussians(self.x, (30.0, 1.0)) + gaussians(self.x, (70.0, 0.4)))

        both = derivative_seed_centers(self.x, y)
        best = derivative_seed_centers(self.x, y, maximum_candidates=1)

        assert both[:2] == pytest.approx([30.0, 70.0], abs=0.5) and best == pytest.approx([30.0], abs=0.5)

    def test_the_direction_selects_peaks_or_dips(self):
        y = self.noisy(gaussians(self.x, (30.0, 1.0)) - gaussians(self.x, (70.0, 0.8)))

        negative = derivative_seed_centers(self.x, y, direction="Negative only")
        positive = derivative_seed_centers(self.x, y, direction="Positive only")
        both = derivative_seed_centers(self.x, y, direction="Positive and negative")

        assert negative[0] == pytest.approx(70.0, abs=0.5) and positive[0] == pytest.approx(30.0, abs=0.5)
        assert any(abs(c - 30.0) < 0.5 for c in both) and any(abs(c - 70.0) < 0.5 for c in both)

    def test_a_noise_free_signal_gives_no_candidates_because_the_noise_estimate_is_the_peak_itself(self):
        assert _derivative_candidates(self.x, gaussians(self.x, (50.0, 1.0)), []) == []


class TestResidualHumps:
    x = np.linspace(0.0, 100.0, 400)

    def test_a_broad_positive_hump_is_reported_with_its_centre_and_width(self):
        residual = np.exp(-(((self.x - 50.0) / 6.0) ** 2))

        candidates = _residual_candidates(self.x, residual, [])

        assert len(candidates) == 1
        prominence, width, centre = candidates[0]
        assert centre == pytest.approx(50.0, abs=0.5) and width > 0.0 and prominence > 0.0

    def test_humps_near_a_known_centre_are_not_reported_again(self):
        residual = np.exp(-(((self.x - 50.0) / 6.0) ** 2))

        assert _residual_candidates(self.x, residual, [52.0, None]) == []

    def test_a_residual_without_positive_values_has_no_humps(self):
        assert _residual_candidates(self.x, np.full(self.x.size, -1.0), []) == []

    def test_humps_at_the_edge_are_ignored(self):
        residual = np.exp(-(((self.x - 1.0) / 3.0) ** 2))

        assert _residual_candidates(self.x, residual, []) == []
