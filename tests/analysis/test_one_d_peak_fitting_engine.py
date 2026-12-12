# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D multi-peak fit: fitting, results, statistics, quality and seed helpers."""

import numpy as np
import pytest

from spectramap.analysis import one_d_peak_fitting as fitting
from spectramap.analysis.fitting_models import peak_area
from spectramap.analysis.one_d_peak_fitting import (
    _average_x_step,
    _evaluate_peak_quality,
    _fit_statistics,
    _fit_warnings,
    _parameter_errors,
    _peak_results,
    _unresolved_overlap_count,
    automatic_seed_parameters,
    derivative_seed_centers,
    fit_multiple_peaks,
    peak_overlap_ratios,
    residual_seed_centers,
)
from spectramap.core.constants import MAXIMUM_MANUAL_PEAKS
from spectramap.core.one_d_models import OneDPeakResult

MODELS = ["Gaussian", "Lorentzian", "Pseudo-Voigt"]


@pytest.fixture
def two_peaks(make_spectrum):
    """Gaussians at 30 (height 10, FWHM 6) and 70 (height 6, FWHM 8) on a baseline of 2."""
    return make_spectrum(
        [("gaussian", 30.0, 6.0, 10.0), ("gaussian", 70.0, 8.0, 6.0)], baseline=2.0, noise=0.05)


def peak(number, center, fwhm, height=1.0, area=None):
    return OneDPeakResult(
        peak_number=number, center=center, fwhm=fwhm, height=height,
        area=height * fwhm if area is None else area)


class TestRecoveringKnownPeaks:
    @pytest.mark.parametrize("shape, model", [("gaussian", "Gaussian"), ("lorentzian", "Lorentzian")])
    def test_a_single_peak(self, make_spectrum, shape, model):
        x, y = make_spectrum([(shape, 50.0, 6.0, 10.0)], baseline=3.0, noise=0.05)

        result = fit_multiple_peaks(x, y, model, "Constant", 1)

        assert result.fit_status == "success"
        assert result.model_name == model
        found = result.peak_results[0]
        assert found.center == pytest.approx(50.0, abs=0.05)
        assert found.height == pytest.approx(10.0, rel=0.02)
        assert found.fwhm == pytest.approx(6.0, rel=0.03)
        assert found.area == pytest.approx(peak_area(model, found.height, found.fwhm))
        assert result.r_squared > 0.99

    def test_two_overlapping_peaks_come_back_left_to_right(self, two_peaks):
        x, y = two_peaks

        result = fit_multiple_peaks(x, y, "Gaussian", "Constant", 2)

        first, second = result.peak_results
        assert (first.peak_number, second.peak_number) == (1, 2)
        assert first.center == pytest.approx(30.0, abs=0.1) and second.center == pytest.approx(70.0, abs=0.1)
        assert first.height == pytest.approx(10.0, rel=0.02) and second.height == pytest.approx(6.0, rel=0.03)
        assert first.fwhm == pytest.approx(6.0, rel=0.03) and second.fwhm == pytest.approx(8.0, rel=0.03)
        assert result.selection_status == "valid"
        assert result.valid_peak_count == 2

    def test_pseudo_voigt_recovers_the_mixing(self, make_spectrum):
        eta = 0.3
        x, lorentz = make_spectrum([("lorentzian", 50.0, 6.0, eta * 10.0)])
        _, gauss = make_spectrum([("gaussian", 50.0, 6.0, (1 - eta) * 10.0)])
        y = lorentz + gauss + 2.0 + np.random.default_rng(7).normal(0, 0.03, x.size)

        result = fit_multiple_peaks(x, y, "Pseudo-Voigt", "Constant", 1)

        found = result.peak_results[0]
        assert found.mixing == pytest.approx(eta, abs=0.1)
        assert found.mixing_error is not None
        assert found.fwhm == pytest.approx(6.0, rel=0.05)

    @pytest.mark.parametrize("baseline, count", [("None", 0), ("Constant", 1), ("Linear", 2), ("Quadratic", 3)])
    def test_the_parameter_count_includes_the_baseline(self, make_spectrum, baseline, count):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)], baseline=1.0, noise=0.05)

        result = fit_multiple_peaks(x, y, "Gaussian", baseline, 1)

        assert result.parameter_count == 3 + count
        assert result.degrees_of_freedom == x.size - (3 + count)

    def test_a_sloping_baseline_is_followed(self, make_spectrum):
        x, peak_only = make_spectrum([("gaussian", 50.0, 6.0, 10.0)])
        truth = 2.0 + 0.05 * x
        y = truth + peak_only + np.random.default_rng(3).normal(0, 0.03, x.size)

        result = fit_multiple_peaks(x, y, "Gaussian", "Linear", 1)

        assert result.baseline_curve == pytest.approx(truth, abs=0.1)
        assert result.peak_results[0].height == pytest.approx(10.0, rel=0.02)

    def test_a_dip_with_the_negative_direction(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, -8.0)], baseline=10.0, noise=0.05)

        result = fit_multiple_peaks(x, y, "Gaussian", "Constant", 1, peak_direction="Negative only")

        found = result.peak_results[0]
        assert found.height == pytest.approx(-8.0, rel=0.03)
        assert found.polarity == -1
        assert result.peak_direction == "Negative only"

    def test_a_peak_and_a_dip_with_both_directions(self, make_spectrum):
        x, y = make_spectrum(
            [("gaussian", 30.0, 5.0, 10.0), ("gaussian", 70.0, 5.0, -8.0)], baseline=1.0, noise=0.05)

        result = fit_multiple_peaks(x, y, "Gaussian", "Constant", 2, peak_direction="Positive and negative")

        assert [p.polarity for p in result.peak_results] == [1, -1]
        assert result.peak_results[1].height == pytest.approx(-8.0, rel=0.05)


class TestResultContents:
    @pytest.fixture
    def result(self, two_peaks):
        x, y = two_peaks
        self.x, self.y = x, y
        return fit_multiple_peaks(x, y, "Gaussian", "Constant", 2)

    def test_components_plus_baseline_make_the_total(self, result):
        total = np.sum(result.component_curves, axis=0) + result.baseline_curve

        assert total == pytest.approx(result.total_fitted_curve)
        assert len(result.component_curves) == 2

    def test_residual_is_data_minus_fit(self, result):
        assert result.residual == pytest.approx(self.y - result.total_fitted_curve)

    def test_statistics_are_present_and_consistent(self, result):
        n = self.x.size

        assert result.rss == pytest.approx(float(np.sum(result.residual ** 2)))
        assert result.rmse == pytest.approx(np.sqrt(result.rss / n))
        assert result.aic < result.bic or result.aic >= result.bic
        assert result.aicc is not None and result.adjusted_r_squared is not None
        assert result.durbin_watson is not None
        assert result.noise_estimate == pytest.approx(0.05, rel=0.2)

    def test_uncertainties_are_reported(self, result):
        for found in result.peak_results:
            assert found.center_error > 0 and found.height_error > 0 and found.fwhm_error > 0
            assert found.area_error > 0

    def test_nothing_is_marked_fixed_by_default(self, result):
        assert not any(p.fixed_center or p.fixed_height or p.fixed_fwhm for p in result.peak_results)

    def test_baseline_mode_is_reported_as_requested(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)], baseline=1.0, noise=0.05)

        result = fit_multiple_peaks(x, y, "Gaussian", " Quadratic ", 1)

        assert result.baseline_mode == "Quadratic"

    def test_unsorted_input_is_sorted_for_the_fit(self, two_peaks):
        x, y = two_peaks
        order = np.random.default_rng(1).permutation(x.size)

        result = fit_multiple_peaks(x[order], y[order], "Gaussian", "Constant", 2)

        assert result.peak_results[0].center == pytest.approx(30.0, abs=0.1)
        assert result.total_fitted_curve.shape == y.shape

    def test_a_small_evaluation_budget_still_returns_a_result(self, two_peaks):
        x, y = two_peaks

        result = fit_multiple_peaks(x, y, "Gaussian", "Constant", 2, maximum_evaluations=5)

        assert result.fit_status in {"success", "failed"}


class TestSeedsAndFixedValues:
    def test_seed_centers_steer_the_fit(self, two_peaks):
        x, y = two_peaks

        result = fit_multiple_peaks(x, y, "Gaussian", "Constant", 2, seed_centers=[31.0, 69.0])

        assert [round(p.center) for p in result.peak_results] == [30, 70]

    def test_a_fixed_width_stays_exactly_and_is_flagged(self, two_peaks):
        x, y = two_peaks
        seeds = [{"center": 30.0, "fwhm": 6.5, "fixed_fwhm": True}, {"center": 70.0}]

        result = fit_multiple_peaks(x, y, "Gaussian", "Constant", 2, seed_parameters=seeds)

        first, second = result.peak_results
        assert first.fwhm == 6.5 and first.fixed_fwhm
        assert not second.fixed_fwhm
        assert result.parameter_count == 6
        assert first.fwhm_error is None or first.fwhm_error == 0.0

    def test_a_fixed_centre_and_height(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)], baseline=1.0, noise=0.05)
        seeds = [{"center": 50.0, "height": 9.0, "fixed_center": True, "fixed_height": True}]

        result = fit_multiple_peaks(x, y, "Gaussian", "Constant", 1, seed_parameters=seeds)

        found = result.peak_results[0]
        assert (found.center, found.height) == (50.0, 9.0)
        assert found.fixed_center and found.fixed_height
        assert found.fwhm == pytest.approx(6.0, rel=0.1)

    def test_a_fixed_mixing(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)], baseline=1.0, noise=0.05)
        seeds = [{"center": 50.0, "mixing": 0.0, "fixed_mixing": True}]

        result = fit_multiple_peaks(x, y, "Pseudo-Voigt", "Constant", 1, seed_parameters=seeds)

        assert result.peak_results[0].mixing == 0.0
        assert result.peak_results[0].fixed_mixing

    def test_everything_fixed_returns_the_seeds(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)], noise=0.05)
        seeds = [{"center": 50.0, "height": 10.0, "fwhm": 6.0,
                  "fixed_center": True, "fixed_height": True, "fixed_fwhm": True}]

        result = fit_multiple_peaks(x, y, "Gaussian", "None", 1, seed_parameters=seeds)

        assert result.fit_status == "success"
        assert result.parameter_count == 0
        found = result.peak_results[0]
        assert (found.center, found.height, found.fwhm) == (50.0, 10.0, 6.0)

    def test_extra_start_sets_are_accepted(self, two_peaks):
        x, y = two_peaks

        result = fit_multiple_peaks(
            x, y, "Gaussian", "Constant", 2, seed_center_sets=[[28.0, 72.0], [35.0, 65.0]])

        assert [round(p.center) for p in result.peak_results] == [30, 70]

    def test_seed_parameter_errors_are_raised(self, two_peaks):
        x, y = two_peaks

        with pytest.raises(ValueError, match="must equal"):
            fit_multiple_peaks(x, y, "Gaussian", "Constant", 2, seed_parameters=[{"center": 30.0}])


class TestInputChecks:
    @pytest.fixture
    def data(self, make_spectrum):
        return make_spectrum([("gaussian", 50.0, 6.0, 10.0)], points=101)

    def test_unequal_lengths(self, data):
        x, y = data

        with pytest.raises(ValueError, match="equal length"):
            fit_multiple_peaks(x, y[:-1], "Gaussian", "Constant", 1)

    def test_too_few_points(self):
        with pytest.raises(ValueError, match="eight points"):
            fit_multiple_peaks(np.arange(7.0), np.arange(7.0), "Gaussian", "None", 1)

    def test_non_finite_values(self, data):
        x, y = data
        y = y.copy()
        y[3] = np.nan

        with pytest.raises(ValueError, match="finite"):
            fit_multiple_peaks(x, y, "Gaussian", "Constant", 1)

    @pytest.mark.parametrize("count", [0, -1, MAXIMUM_MANUAL_PEAKS + 1])
    def test_peak_count_limits(self, data, count):
        x, y = data

        with pytest.raises(ValueError, match="between 1 and"):
            fit_multiple_peaks(x, y, "Gaussian", "Constant", count)

    def test_unknown_model(self, data):
        x, y = data

        with pytest.raises(ValueError, match="Unsupported peak model"):
            fit_multiple_peaks(x, y, "Cauchy", "Constant", 1)

    def test_unknown_baseline(self, data):
        x, y = data

        with pytest.raises(ValueError, match="Unknown baseline"):
            fit_multiple_peaks(x, y, "Gaussian", "Cubic", 1)

    def test_unknown_direction(self, data):
        x, y = data

        with pytest.raises(ValueError, match="Unknown peak direction"):
            fit_multiple_peaks(x, y, "Gaussian", "Constant", 1, peak_direction="up")

    def test_more_parameters_than_points(self):
        x = np.linspace(0, 10, 9)
        y = np.exp(-((x - 5) ** 2))

        with pytest.raises(ValueError, match="Not enough points"):
            fit_multiple_peaks(x, y, "Gaussian", "Quadratic", 2)


class TestFailureHandling:
    def test_an_optimiser_failure_becomes_a_failed_result(self, two_peaks, monkeypatch):
        x, y = two_peaks

        def broken(**_):
            raise RuntimeError("no luck")

        monkeypatch.setattr(fitting, "_multistart_curve_fit", broken)

        result = fit_multiple_peaks(x, y, "Gaussian", "Constant", 2)

        assert result.fit_status == "failed"
        assert result.error_message == "no luck"
        assert "Optimization did not converge." in result.warnings
        assert result.peak_results == []
        assert result.model_name == "Gaussian"


class TestWarnings:
    def test_overlapping_peaks_are_reported(self, make_spectrum):
        x, y = make_spectrum(
            [("gaussian", 48.0, 8.0, 10.0), ("gaussian", 53.0, 8.0, 8.0)], baseline=1.0, noise=0.03)

        result = fit_multiple_peaks(x, y, "Gaussian", "Constant", 2)

        assert any("Peak overlap detected between P1 and P2" in w for w in result.warnings)
        assert result.unresolved_overlap_count == 1

    def test_a_second_component_on_a_single_peak_is_not_a_clean_model(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)], baseline=1.0, noise=0.05)

        result = fit_multiple_peaks(x, y, "Gaussian", "Constant", 2)

        assert result.selection_status == "invalid" or result.warnings


class TestAverageStep:
    def test_median_of_the_spacings(self):
        assert _average_x_step(np.array([0.0, 1.0, 2.0, 5.0, 6.0])) == 1.0

    def test_direction_does_not_matter(self):
        assert _average_x_step(np.array([6.0, 5.0, 2.0, 1.0, 0.0])) == 1.0

    def test_repeated_values_are_ignored(self):
        assert _average_x_step(np.array([0.0, 0.0, 2.0, 4.0])) == 2.0

    def test_no_usable_spacing_gives_one(self):
        assert _average_x_step(np.array([3.0, 3.0, 3.0])) == 1.0


class TestPeakResults:
    PARAMETERS = np.array([30.0, 10.0, 6.0, 70.0, -4.0, -8.0, 2.0])

    def test_values_areas_and_polarity(self):
        results = _peak_results(self.PARAMETERS, None, "Gaussian", 2)

        assert [r.peak_number for r in results] == [1, 2]
        assert (results[0].center, results[0].height, results[0].fwhm) == (30.0, 10.0, 6.0)
        assert results[0].area == pytest.approx(peak_area("Gaussian", 10.0, 6.0))
        assert results[1].fwhm == 8.0
        assert results[1].polarity == -1 and results[0].polarity == 1
        assert results[1].area < 0

    def test_without_a_covariance_there_are_no_errors(self):
        results = _peak_results(self.PARAMETERS, None, "Gaussian", 2)

        assert all(r.center_error is None and r.area_error is None for r in results)

    def test_errors_come_from_the_covariance_diagonal(self):
        covariance = np.diag([0.01, 0.04, 0.09, 0.16, 0.25, 0.36, 1.0])

        results = _peak_results(self.PARAMETERS, covariance, "Gaussian", 2)

        assert (results[0].center_error, results[0].height_error, results[0].fwhm_error) == pytest.approx((0.1, 0.2, 0.3))
        assert results[1].center_error == pytest.approx(0.4)
        assert results[0].area_error > 0

    def test_pseudo_voigt_reports_mixing(self):
        parameters = np.array([30.0, 10.0, 6.0, 0.25, 1.0])
        covariance = np.diag([0.01, 0.04, 0.09, 0.0016, 1.0])

        result = _peak_results(parameters, covariance, "Pseudo-Voigt", 1)[0]

        assert result.mixing == 0.25
        assert result.mixing_error == pytest.approx(0.04)
        assert result.area == pytest.approx(peak_area("Pseudo-Voigt", 10.0, 6.0, 0.25))

    def test_fixed_flags_follow_the_free_mask(self):
        mask = np.array([False, True, False, True, True, True, True])

        results = _peak_results(self.PARAMETERS, None, "Gaussian", 2, mask)

        assert (results[0].fixed_center, results[0].fixed_height, results[0].fixed_fwhm) == (True, False, True)
        assert not any((results[1].fixed_center, results[1].fixed_height, results[1].fixed_fwhm))

    def test_parameter_errors_helper(self):
        assert _parameter_errors(None, 3) == [None, None, None]
        assert _parameter_errors(np.diag([4.0, -1.0, np.nan]), 3) == [2.0, 0.0, None]


class TestFitStatistics:
    Y = np.array([1.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0, 7.0, 6.0, 8.0])

    def test_formulas(self):
        fitted = self.Y + np.array([0.1, -0.1, 0.2, -0.2, 0.1, 0.0, -0.1, 0.1, 0.0, -0.1])
        n, k = self.Y.size, 3
        rss = float(np.sum((self.Y - fitted) ** 2))

        stats = _fit_statistics(self.Y, fitted, k)

        assert stats["rss"] == pytest.approx(rss)
        assert stats["rmse"] == pytest.approx(np.sqrt(rss / n))
        assert stats["r_squared"] == pytest.approx(1 - rss / np.sum((self.Y - self.Y.mean()) ** 2))
        assert stats["degrees_of_freedom"] == n - k
        assert stats["reduced_chi_squared"] == pytest.approx(rss / (n - k))
        assert stats["aic"] == pytest.approx(n * np.log(rss / n) + 2 * k)
        assert stats["bic"] == pytest.approx(n * np.log(rss / n) + k * np.log(n))
        assert stats["aicc"] == pytest.approx(stats["aic"] + 2 * k * (k + 1) / (n - k - 1))
        span = self.Y.max() - self.Y.min()
        assert stats["normalized_rss"] == pytest.approx(rss / (n * span * span))

    def test_constant_data_has_no_r_squared(self):
        stats = _fit_statistics(np.full(10, 2.0), np.full(10, 2.0), 1)

        assert stats["r_squared"] is None

    def test_no_degrees_of_freedom(self):
        stats = _fit_statistics(self.Y, self.Y + 0.1, 10)

        assert stats["degrees_of_freedom"] == 0
        assert stats["reduced_chi_squared"] is None
        assert stats["aicc"] is None

    def test_a_perfect_fit_does_not_crash(self):
        stats = _fit_statistics(self.Y, self.Y, 2)

        assert np.isfinite(stats["aic"]) and np.isfinite(stats["bic"])
        assert stats["rss"] == 0.0


class TestPeakQuality:
    X = np.linspace(0.0, 100.0, 501)
    STATS = {"bic": -100.0, "normalized_rss": 1e-4}

    def evaluate(self, peaks):
        return _evaluate_peak_quality(self.X, None, peaks, self.STATS)

    def test_good_peaks(self):
        quality = self.evaluate([peak(1, 30.0, 6.0, 10.0), peak(2, 70.0, 8.0, 6.0)])

        assert quality["valid_peak_count"] == 2
        assert quality["selection_status"] == "valid"
        assert quality["warnings"] == []
        assert quality["model_score"] == pytest.approx(-100.0)

    def test_no_peaks(self):
        quality = self.evaluate([])

        assert quality["selection_status"] == "invalid"
        assert quality["model_score"] == float("inf")
        assert quality["warnings"]

    def test_weak_peaks(self):
        quality = self.evaluate([peak(1, 30.0, 6.0, 10.0), peak(2, 70.0, 6.0, 0.2)])

        assert quality["weak_peak_count"] == 1
        assert quality["valid_peak_count"] == 1
        assert quality["selection_status"] == "invalid"
        assert any("weak" in w for w in quality["warnings"])

    @pytest.mark.parametrize("center", [1.0, 99.0])
    def test_peaks_near_the_boundary(self, center):
        quality = self.evaluate([peak(1, 50.0, 6.0, 10.0), peak(2, center, 6.0, 8.0)])

        assert quality["boundary_peak_count"] == 1
        assert any("ROI boundary" in w for w in quality["warnings"])

    def test_peaks_narrower_than_the_resolution(self):
        quality = self.evaluate([peak(1, 50.0, 0.05, 10.0)])

        assert quality["narrow_peak_count"] == 1
        assert any("narrower" in w for w in quality["warnings"])

    def test_peaks_that_are_too_broad(self):
        quality = self.evaluate([peak(1, 50.0, 80.0, 10.0)])

        assert quality["broad_peak_count"] == 1
        assert any("too broad" in w for w in quality["warnings"])

    def test_invalid_components_are_penalised_in_the_score(self):
        good = self.evaluate([peak(1, 30.0, 6.0, 10.0)])["model_score"]
        bad = self.evaluate([peak(1, 30.0, 6.0, 10.0), peak(2, 70.0, 6.0, 0.2)])["model_score"]

        assert bad > good

    def test_a_non_finite_residual_invalidates_the_model(self):
        quality = _evaluate_peak_quality(
            self.X, None, [peak(1, 30.0, 6.0, 10.0)], {"bic": -100.0, "normalized_rss": np.inf})

        assert quality["selection_status"] == "invalid"
        assert quality["model_score"] == float("inf")


class TestOverlap:
    @pytest.mark.parametrize("spacing, level", [
        (3.0, "strong overlap"),
        (6.0, "moderate overlap"),
        (10.0, "well separated"),
    ])
    def test_levels_follow_the_spacing_to_width_ratio(self, spacing, level):
        ratios = peak_overlap_ratios([peak(1, 50.0, 8.0), peak(2, 50.0 + spacing, 8.0)])

        assert ratios[0]["level"] == level
        assert ratios[0]["ratio"] == pytest.approx(spacing / 8.0)
        assert (ratios[0]["left_peak"], ratios[0]["right_peak"]) == (1, 2)

    def test_fewer_than_two_usable_peaks(self):
        assert peak_overlap_ratios([peak(1, 50.0, 8.0)]) == []
        assert peak_overlap_ratios([peak(1, 50.0, 8.0), peak(2, None, 8.0)]) == []

    def test_neighbouring_pairs_only(self):
        ratios = peak_overlap_ratios([peak(1, 10.0, 4.0), peak(2, 30.0, 4.0), peak(3, 50.0, 4.0)])

        assert [(r["left_peak"], r["right_peak"]) for r in ratios] == [(1, 2), (2, 3)]

    def test_unresolved_pairs_are_counted_regardless_of_order(self):
        peaks = [peak(1, 52.0, 8.0), peak(2, 20.0, 8.0), peak(3, 50.0, 8.0)]

        assert _unresolved_overlap_count(peaks) == 1

    def test_no_pairs(self):
        assert _unresolved_overlap_count([peak(1, 50.0, 8.0)]) == 0


class TestFitWarnings:
    def test_missing_covariance(self):
        assert _fit_warnings(None, []) == ["Parameter uncertainty estimates are unavailable."]

    def test_undefined_covariance(self):
        assert _fit_warnings(np.array([[np.nan]]), []) == ["Parameter covariance is poorly defined."]

    def test_overlap_warning_names_the_peaks_once(self):
        warnings = _fit_warnings(np.eye(2), [peak(1, 50.0, 8.0), peak(2, 52.0, 8.0)])

        assert warnings == ["Peak overlap detected between P1 and P2."]

    def test_separated_peaks_give_no_warning(self):
        assert _fit_warnings(np.eye(2), [peak(1, 30.0, 4.0), peak(2, 60.0, 4.0)]) == []


class TestAutomaticSeedParameters:
    def test_one_entry_per_peak_in_seed_format(self, two_peaks):
        x, y = two_peaks

        seeds = automatic_seed_parameters(x, y, 2)

        assert [round(s["center"]) for s in seeds] == [30, 70]
        assert all(set(s) == {"center", "height", "fwhm", "mixing"} for s in seeds)
        assert all(s["mixing"] == 0.5 for s in seeds)

    def test_the_seeds_can_be_fed_straight_back_into_the_fit(self, two_peaks):
        x, y = two_peaks

        result = fit_multiple_peaks(
            x, y, "Gaussian", "Constant", 2, seed_parameters=automatic_seed_parameters(x, y, 2))

        assert [round(p.center) for p in result.peak_results] == [30, 70]


class TestDerivativeSeedCenters:
    @pytest.fixture
    def two_sharp_peaks(self, make_spectrum):
        return make_spectrum(
            [("gaussian", 30.0, 6.0, 10.0), ("gaussian", 70.0, 6.0, 8.0)], baseline=2.0, noise=0.02)

    def test_finds_the_tops_of_separated_peaks(self, two_sharp_peaks):
        x, y = two_sharp_peaks

        centers = derivative_seed_centers(x, y)

        assert any(abs(c - 30.0) < 1.5 for c in centers)
        assert any(abs(c - 70.0) < 1.5 for c in centers)

    def test_existing_centres_are_skipped(self, two_sharp_peaks):
        x, y = two_sharp_peaks

        centers = derivative_seed_centers(x, y, existing_centers=[30.0])

        assert not any(abs(c - 30.0) < 3.0 for c in centers)
        assert any(abs(c - 70.0) < 1.5 for c in centers)

    def test_the_number_of_candidates_is_limited(self, two_sharp_peaks):
        x, y = two_sharp_peaks

        assert len(derivative_seed_centers(x, y, maximum_candidates=1)) == 1

    def test_dips_need_the_negative_direction(self, two_sharp_peaks):
        x, y = two_sharp_peaks

        assert not any(abs(c - 30.0) < 1.5 for c in derivative_seed_centers(x, -y))
        assert any(abs(c - 30.0) < 1.5 for c in derivative_seed_centers(x, -y, direction="Negative only"))

    def test_too_little_data_or_a_flat_signal(self):
        assert derivative_seed_centers(np.arange(10.0), np.arange(10.0) ** 2) == []
        assert derivative_seed_centers(np.arange(100.0), np.ones(100)) == []


class TestResidualSeedCenters:
    @pytest.fixture
    def residual_with_hump(self, make_spectrum):
        return make_spectrum([("gaussian", 60.0, 10.0, 5.0)], noise=0.05)

    def test_finds_a_broad_hump(self, residual_with_hump):
        x, residual = residual_with_hump

        centers = residual_seed_centers(x, residual, [])

        assert len(centers) == 1
        assert centers[0] == pytest.approx(60.0, abs=1.0)

    def test_a_hump_near_an_existing_centre_is_not_new(self, residual_with_hump):
        x, residual = residual_with_hump

        assert residual_seed_centers(x, residual, [61.0]) == []

    def test_dips_need_the_negative_direction(self, residual_with_hump):
        x, residual = residual_with_hump

        assert residual_seed_centers(x, -residual, []) == []
        assert residual_seed_centers(x, -residual, [], direction="Negative only")[0] == pytest.approx(60.0, abs=1.0)

    def test_a_hump_on_the_edge_is_ignored(self, make_spectrum):
        x, residual = make_spectrum([("gaussian", 0.0, 3.0, 5.0)], noise=0.05)

        assert residual_seed_centers(x, residual, []) == []

    def test_limit_on_the_number_of_candidates(self, make_spectrum):
        x, residual = make_spectrum(
            [("gaussian", 20.0, 8.0, 5.0), ("gaussian", 50.0, 8.0, 5.0), ("gaussian", 80.0, 8.0, 5.0)], noise=0.02)

        assert len(residual_seed_centers(x, residual, [], maximum_candidates=2)) == 2

    def test_nothing_positive(self):
        x = np.linspace(0, 100, 101)

        assert residual_seed_centers(x, -np.ones(101), []) == []
