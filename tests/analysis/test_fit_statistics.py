# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Least-squares fit statistics shared by 1D and 2D fitting."""

import math

import numpy as np
import pytest

from spectramap.analysis.fit_statistics import (
    calculate_adjusted_r_squared,
    calculate_aic,
    calculate_aicc,
    calculate_bic,
    calculate_durbin_watson,
    calculate_fit_statistics,
    calculate_r_squared,
    calculate_reduced_chi_squared,
    calculate_residual,
    calculate_residual_variance,
    calculate_rmse,
    calculate_rss,
    estimate_residual_noise,
    validate_fit_arrays,
)

RAW = np.array([1.0, 2.0, 3.0, 4.0])
FIT = np.array([1.1, 1.9, 3.2, 3.8])


class TestValidateFitArrays:
    def test_returns_flat_float_arrays(self):
        raw, fitted = validate_fit_arrays([[1, 2], [3, 4]], [1, 2, 3, 4])

        assert raw.shape == fitted.shape == (4,)
        assert raw.dtype == float

    def test_different_lengths(self):
        with pytest.raises(ValueError, match="same length"):
            validate_fit_arrays([1, 2, 3], [1, 2])

    def test_empty_arrays(self):
        with pytest.raises(ValueError, match="empty"):
            validate_fit_arrays([], [])

    def test_non_finite_raw_data(self):
        with pytest.raises(ValueError, match="Raw data"):
            validate_fit_arrays([1, np.nan], [1, 2])

    def test_non_finite_fitted_data(self):
        with pytest.raises(ValueError, match="Fitted data"):
            validate_fit_arrays([1, 2], [1, np.inf])


class TestBasicErrors:
    def test_residual_is_measured_minus_fitted(self):
        assert calculate_residual([5.0, 5.0], [3.0, 7.0]).tolist() == [2.0, -2.0]

    def test_rss_and_rmse(self):
        raw, fitted = [1.0, 2.0, 3.0], [1.0, 2.0, 5.0]

        assert calculate_rss(raw, fitted) == pytest.approx(4.0)
        assert calculate_rmse(raw, fitted) == pytest.approx(math.sqrt(4.0 / 3.0))

    def test_perfect_fit_has_no_error(self):
        assert calculate_rss(RAW, RAW) == 0.0
        assert calculate_rmse(RAW, RAW) == 0.0


class TestRSquared:
    def test_perfect_fit(self):
        assert calculate_r_squared(RAW, RAW) == pytest.approx(1.0)

    def test_fitting_the_mean_gives_zero(self):
        assert calculate_r_squared(RAW, np.full(4, RAW.mean())) == pytest.approx(0.0)

    def test_known_value(self):
        expected = 1 - np.sum((RAW - FIT) ** 2) / np.sum((RAW - RAW.mean()) ** 2)

        assert calculate_r_squared(RAW, FIT) == pytest.approx(expected)

    def test_can_be_negative_for_a_bad_model(self):
        assert calculate_r_squared(RAW, RAW[::-1]) < 0

    def test_constant_data_has_no_r_squared(self):
        assert math.isnan(calculate_r_squared([2.0, 2.0, 2.0], [2.0, 2.0, 2.0]))

    def test_adjusted_value(self):
        raw = np.arange(10, dtype=float)
        fitted = raw + np.array([0.1, -0.2, 0.1, 0.0, 0.2, -0.1, 0.0, 0.1, -0.1, 0.0])
        r_squared = calculate_r_squared(raw, fitted)

        expected = 1 - (1 - r_squared) * 9 / 7

        assert calculate_adjusted_r_squared(raw, fitted, 3) == pytest.approx(expected)

    def test_adjusted_value_needs_spare_degrees_of_freedom(self):
        assert math.isnan(calculate_adjusted_r_squared(RAW, FIT, 4))
        assert math.isnan(calculate_adjusted_r_squared([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], 1))

    def test_adjusted_is_lower_than_plain_for_imperfect_fits(self):
        assert calculate_adjusted_r_squared(RAW, FIT, 2) < calculate_r_squared(RAW, FIT)


class TestVarianceAndChiSquared:
    def test_residual_variance(self):
        assert calculate_residual_variance(RAW, FIT, 2) == pytest.approx(
            calculate_rss(RAW, FIT) / 2)

    def test_residual_variance_needs_degrees_of_freedom(self):
        assert math.isnan(calculate_residual_variance(RAW, FIT, 4))

    def test_reduced_chi_squared_needs_uncertainties(self):
        assert math.isnan(calculate_reduced_chi_squared(RAW, FIT, 2))

    def test_reduced_chi_squared_value(self):
        sigma = [0.1, 0.1, 0.2, 0.2]
        expected = np.sum(((RAW - FIT) / np.array(sigma)) ** 2) / 2

        assert calculate_reduced_chi_squared(RAW, FIT, 2, sigma) == pytest.approx(expected)

    def test_unit_uncertainties_equal_the_residual_variance(self):
        assert calculate_reduced_chi_squared(RAW, FIT, 2, np.ones(4)) == pytest.approx(
            calculate_residual_variance(RAW, FIT, 2))

    def test_uncertainty_length_must_match(self):
        with pytest.raises(ValueError, match="match"):
            calculate_reduced_chi_squared(RAW, FIT, 2, [1.0, 1.0])

    @pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
    def test_uncertainties_must_be_finite_and_positive(self, bad):
        with pytest.raises(ValueError, match="positive"):
            calculate_reduced_chi_squared(RAW, FIT, 2, [1.0, 1.0, 1.0, bad])


class TestInformationCriteria:
    def test_aic_and_bic_formulas(self):
        rss, n, k = calculate_rss(RAW, FIT), 4, 2

        assert calculate_aic(RAW, FIT, k) == pytest.approx(n * math.log(rss / n) + 2 * k)
        assert calculate_bic(RAW, FIT, k) == pytest.approx(n * math.log(rss / n) + k * math.log(n))

    def test_aicc_adds_the_small_sample_correction(self):
        raw = np.arange(12, dtype=float)
        fitted = raw + np.linspace(-0.3, 0.3, 12)
        k = 3

        expected = calculate_aic(raw, fitted, k) + 2 * k * (k + 1) / (12 - k - 1)

        assert calculate_aicc(raw, fitted, k) == pytest.approx(expected)

    def test_aicc_is_undefined_for_tiny_samples(self):
        assert math.isnan(calculate_aicc(RAW, FIT, 3))

    def test_perfect_fits_give_minus_infinity(self):
        assert calculate_aic(RAW, RAW, 2) == float("-inf")
        assert calculate_bic(RAW, RAW, 2) == float("-inf")
        assert calculate_aicc(RAW, RAW, 1) == float("-inf")

    def test_extra_parameters_are_penalised_at_equal_error(self):
        raw = np.arange(50, dtype=float)
        fitted = raw + 0.1 * np.sin(raw)

        assert calculate_aic(raw, fitted, 6) > calculate_aic(raw, fitted, 3)
        assert calculate_bic(raw, fitted, 6) > calculate_bic(raw, fitted, 3)

    def test_bic_penalises_more_than_aic_for_larger_samples(self):
        raw = np.arange(50, dtype=float)
        fitted = raw + 0.1 * np.sin(raw)
        difference_aic = calculate_aic(raw, fitted, 6) - calculate_aic(raw, fitted, 3)
        difference_bic = calculate_bic(raw, fitted, 6) - calculate_bic(raw, fitted, 3)

        assert difference_bic > difference_aic

    def test_a_better_fit_scores_lower(self):
        raw = np.arange(30, dtype=float)

        assert calculate_bic(raw, raw + 0.01, 3) < calculate_bic(raw, raw + 1.0, 3)


class TestResidualDiagnostics:
    def test_alternating_residuals(self):
        assert calculate_durbin_watson([1, -1, 1, -1], [0, 0, 0, 0]) == pytest.approx(3.0)

    def test_smooth_residuals_are_near_zero(self):
        residual = np.linspace(-1, 1, 200)

        assert calculate_durbin_watson(residual, np.zeros(200)) < 0.01

    def test_white_noise_is_near_two(self, rng):
        residual = rng.normal(0, 1, 5000)

        assert calculate_durbin_watson(residual, np.zeros(5000)) == pytest.approx(2.0, abs=0.15)

    def test_undefined_cases(self):
        assert math.isnan(calculate_durbin_watson([1.0, 2.0], [1.0, 2.0]))
        assert math.isnan(calculate_durbin_watson([1.0], [0.0]))

    def test_noise_estimate_matches_the_true_noise(self, rng):
        residual = rng.normal(0, 2.0, 20000)

        assert estimate_residual_noise(residual, np.zeros(20000)) == pytest.approx(2.0, rel=0.05)

    def test_noise_estimate_ignores_outliers(self, rng):
        residual = rng.normal(0, 2.0, 5000)
        residual[:20] = 500.0

        assert estimate_residual_noise(residual, np.zeros(5000)) == pytest.approx(2.0, rel=0.1)

    def test_noise_estimate_ignores_a_constant_offset(self, rng):
        residual = rng.normal(0, 1.0, 5000) + 100.0

        assert estimate_residual_noise(residual, np.zeros(5000)) == pytest.approx(1.0, rel=0.1)


class TestCalculateFitStatistics:
    def test_contains_every_statistic(self):
        statistics = calculate_fit_statistics(RAW, FIT, 2)

        assert set(statistics) == {
            "point_count", "parameter_count", "degrees_of_freedom", "rss", "rmse",
            "r_squared", "adjusted_r_squared", "residual_variance",
            "reduced_chi_squared", "aic", "aicc", "bic", "durbin_watson",
            "residual_noise",
        }

    def test_values_agree_with_the_individual_functions(self):
        statistics = calculate_fit_statistics(RAW, FIT, 2)

        assert statistics["point_count"] == 4
        assert statistics["parameter_count"] == 2
        assert statistics["degrees_of_freedom"] == 2
        assert statistics["rss"] == pytest.approx(calculate_rss(RAW, FIT))
        assert statistics["r_squared"] == pytest.approx(calculate_r_squared(RAW, FIT))
        assert statistics["bic"] == pytest.approx(calculate_bic(RAW, FIT, 2))
        assert statistics["residual_noise"] == pytest.approx(estimate_residual_noise(RAW, FIT))

    def test_chi_squared_appears_only_with_uncertainties(self):
        without = calculate_fit_statistics(RAW, FIT, 2)
        with_sigma = calculate_fit_statistics(RAW, FIT, 2, uncertainties=np.ones(4))

        assert math.isnan(without["reduced_chi_squared"])
        assert with_sigma["reduced_chi_squared"] == pytest.approx(without["residual_variance"])

    def test_invalid_input_is_rejected(self):
        with pytest.raises(ValueError):
            calculate_fit_statistics([1, 2, 3], [1, 2], 1)
