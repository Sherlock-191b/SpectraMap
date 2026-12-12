# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Baseline estimation for 1D data."""

import numpy as np
import pytest

from spectramap.analysis.one_d_baseline import calculate_baseline


@pytest.fixture
def sloped_peak(make_spectrum):
    """A straight baseline 2 + 0.05 x under one Gaussian peak of height 10."""
    x, peak = make_spectrum([("gaussian", 50.0, 6.0, 10.0)])
    return x, 2.0 + 0.05 * x + peak, 2.0 + 0.05 * x


@pytest.fixture
def curved_peaks(make_spectrum):
    """A smooth curved baseline under two peaks."""
    x, peaks = make_spectrum([("gaussian", 35.0, 5.0, 8.0), ("gaussian", 65.0, 5.0, 12.0)])
    truth = 5.0 + 0.03 * x + 0.0002 * (x - 50.0) ** 2
    return x, truth + peaks, truth


class TestInputChecks:
    def test_unequal_lengths(self):
        with pytest.raises(ValueError, match="equal length"):
            calculate_baseline([1, 2, 3], [1, 2], "Linear")

    def test_too_few_points(self):
        with pytest.raises(ValueError, match="two data points"):
            calculate_baseline([1], [1], "Linear")

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_non_finite_values(self, bad):
        with pytest.raises(ValueError, match="finite"):
            calculate_baseline([1, 2, 3], [1, bad, 3], "Linear")

    def test_unknown_method(self):
        with pytest.raises(ValueError, match="Unsupported baseline method"):
            calculate_baseline([1, 2, 3], [1, 2, 3], "Magic")

    def test_unknown_direction(self):
        with pytest.raises(ValueError, match="Unknown peak direction"):
            calculate_baseline([1, 2, 3], [1, 2, 3], "Polynomial", {"direction": "up"})


class TestResultObject:
    def test_none_method_leaves_the_data_unchanged(self):
        result = calculate_baseline([1, 2, 3], [4, 5, 6], "None")

        assert result.method == "None"
        assert result.baseline_values.tolist() == [0.0, 0.0, 0.0]
        assert result.corrected_values.tolist() == [4.0, 5.0, 6.0]

    def test_corrected_is_data_minus_baseline(self, sloped_peak):
        x, y, _ = sloped_peak

        result = calculate_baseline(x, y, "Polynomial")

        assert result.corrected_values == pytest.approx(y - result.baseline_values)

    def test_method_name_is_trimmed_and_options_are_recorded(self):
        result = calculate_baseline([1, 2, 3], [1, 2, 3], "  Linear ", {"edge_points": 1})

        assert result.method == "Linear"
        assert result.parameters == {"edge_points": 1}

    def test_inputs_are_not_modified(self, sloped_peak):
        x, y, _ = sloped_peak
        x_copy, y_copy = x.copy(), y.copy()

        calculate_baseline(x, y, "Polynomial")
        calculate_baseline(x, y, "AsLS")

        assert np.array_equal(x, x_copy) and np.array_equal(y, y_copy)


class TestLinear:
    def test_recovers_a_straight_line_under_a_peak(self, sloped_peak):
        x, y, truth = sloped_peak

        result = calculate_baseline(x, y, "Linear")

        assert result.baseline_values == pytest.approx(truth, abs=0.05)
        assert result.corrected_values[500] == pytest.approx(10.0, abs=0.1)

    def test_pure_line_is_removed_exactly(self):
        x = np.linspace(0, 10, 11)

        result = calculate_baseline(x, 3.0 + 2.0 * x, "Linear", {"edge_points": 1})

        assert np.allclose(result.corrected_values, 0.0, atol=1e-9)

    def test_unsorted_data_keeps_its_order(self, sloped_peak):
        x, y, truth = sloped_peak
        order = np.random.default_rng(3).permutation(x.size)

        result = calculate_baseline(x[order], y[order], "Linear")

        assert result.baseline_values == pytest.approx(truth[order], abs=0.05)

    def test_repeated_x_everywhere_gives_the_mean_of_the_ends(self):
        result = calculate_baseline([1, 1, 1, 1], [1, 2, 3, 4], "Linear")

        assert result.baseline_values.tolist() == [2.5] * 4

    def test_edge_points_averaging_reduces_the_effect_of_a_noisy_end(self):
        x = np.linspace(0, 100, 101)
        y = np.full_like(x, 5.0)
        y[0] += 50.0

        single = calculate_baseline(x, y, "Linear", {"edge_points": 1})
        averaged = calculate_baseline(x, y, "Linear", {"edge_points": 10})

        assert abs(averaged.baseline_values[50] - 5.0) < abs(single.baseline_values[50] - 5.0)


class TestPolynomial:
    def test_exact_quadratic_is_recovered(self):
        x = np.linspace(0, 100, 201)
        y = 3.0 + 0.5 * x + 0.01 * x**2

        for iterative in (True, False):
            result = calculate_baseline(x, y, "Polynomial", {"degree": 2, "iterative": iterative})

            assert result.baseline_values == pytest.approx(y, rel=1e-6, abs=1e-6)

    def test_iteration_ignores_the_peaks(self, curved_peaks):
        x, y, truth = curved_peaks

        plain = calculate_baseline(x, y, "Polynomial", {"degree": 2, "iterative": False})
        clipped = calculate_baseline(x, y, "Polynomial", {"degree": 2, "iterative": True})

        plain_error = np.max(np.abs(plain.baseline_values - truth))
        clipped_error = np.max(np.abs(clipped.baseline_values - truth))

        assert clipped_error < 0.6 * plain_error

    def test_corrected_peaks_have_their_true_heights(self, curved_peaks):
        x, y, _ = curved_peaks

        corrected = calculate_baseline(x, y, "Polynomial", {"degree": 2}).corrected_values

        assert corrected[350] == pytest.approx(8.0, abs=0.7)
        assert corrected[650] == pytest.approx(12.0, abs=0.7)

    def test_negative_direction_follows_the_upper_envelope(self, make_spectrum):
        x, dip = make_spectrum([("gaussian", 50.0, 6.0, -6.0)])
        truth = 10.0 + 0.04 * x
        y = truth + dip

        result = calculate_baseline(x, y, "Polynomial", {"degree": 1, "direction": "Negative only"})

        assert result.baseline_values == pytest.approx(truth, abs=0.3)
        assert result.corrected_values[500] == pytest.approx(-6.0, abs=0.4)

    def test_both_directions_is_a_plain_fit(self, curved_peaks):
        x, y, _ = curved_peaks

        both = calculate_baseline(x, y, "Polynomial", {"degree": 2, "direction": "Positive and negative"})
        plain = calculate_baseline(x, y, "Polynomial", {"degree": 2, "iterative": False})

        assert both.baseline_values == pytest.approx(plain.baseline_values)

    def test_degree_is_limited_by_the_number_of_points(self):
        result = calculate_baseline([1, 2, 3], [1, 4, 9], "Polynomial", {"degree": 10})

        assert result.baseline_values.shape == (3,)
        assert np.all(np.isfinite(result.baseline_values))

    def test_constant_x_does_not_crash(self):
        result = calculate_baseline([5.0, 5.0, 5.0, 5.0], [1, 2, 3, 4], "Polynomial", {"degree": 0})

        assert np.all(np.isfinite(result.baseline_values))


class TestAsLS:
    def test_follows_a_curved_baseline_under_peaks(self, curved_peaks):
        x, y, truth = curved_peaks

        result = calculate_baseline(x, y, "AsLS")

        away_from_peaks = (x < 20) | ((x > 45) & (x < 55)) | (x > 80)

        assert np.max(np.abs(result.baseline_values - truth)[away_from_peaks]) < 0.6
        assert result.corrected_values[350] == pytest.approx(8.0, abs=1.0)
        assert result.corrected_values[650] == pytest.approx(12.0, abs=1.0)

    def test_als_is_an_older_name_for_the_same_method(self, curved_peaks):
        x, y, _ = curved_peaks

        als = calculate_baseline(x, y, "ALS")
        asls = calculate_baseline(x, y, "AsLS")

        assert als.baseline_values == pytest.approx(asls.baseline_values)

    def test_unsorted_unevenly_spaced_data_keeps_its_order(self):
        rng = np.random.default_rng(5)
        x = np.sort(rng.uniform(0, 100, 300))
        truth = 4.0 + 0.02 * x
        y = truth + 9.0 * np.exp(-0.5 * ((x - 50.0) / 4.0) ** 2)
        order = rng.permutation(x.size)

        result = calculate_baseline(x[order], y[order], "AsLS", {"lambda": 1e5})

        assert result.baseline_values.shape == x.shape
        assert np.max(np.abs(result.baseline_values - truth[order])) < 1.0

    def test_dips_with_negative_direction(self, make_spectrum):
        x, dip = make_spectrum([("gaussian", 50.0, 6.0, -8.0)])
        truth = 10.0 + 0.02 * x

        result = calculate_baseline(x, truth + dip, "AsLS", {"direction": "Negative only"})

        assert abs(result.corrected_values[500] - (-8.0)) < 1.0

    def test_both_directions_runs(self, curved_peaks):
        x, y, _ = curved_peaks

        result = calculate_baseline(x, y, "AsLS", {"direction": "Positive and negative"})

        assert np.all(np.isfinite(result.baseline_values))

    def test_very_short_data_falls_back_to_a_line(self):
        result = calculate_baseline([1.0, 2.0], [3.0, 5.0], "AsLS")

        assert result.baseline_values.tolist() == pytest.approx([3.0, 5.0])

    @pytest.mark.parametrize("options, message", [
        ({"lambda": 0}, "lambda"),
        ({"lambda": -5}, "lambda"),
        ({"asymmetry": 0}, "asymmetry"),
        ({"asymmetry": 1}, "asymmetry"),
        ({"iterations": 0}, "iterations"),
    ])
    def test_invalid_settings(self, options, message):
        x = np.linspace(0, 10, 50)

        with pytest.raises(ValueError, match=message):
            calculate_baseline(x, x**0.5, "AsLS", options)

    def test_smoother_baseline_with_larger_lambda(self, curved_peaks):
        x, y, _ = curved_peaks

        stiff = calculate_baseline(x, y, "AsLS", {"lambda": 1e8}).baseline_values
        loose = calculate_baseline(x, y, "AsLS", {"lambda": 1e2}).baseline_values

        assert np.sum(np.diff(stiff, 2) ** 2) < np.sum(np.diff(loose, 2) ** 2)
