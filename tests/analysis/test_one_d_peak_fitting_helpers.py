# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Numerical building blocks of the 1D multi-peak fit (model, Jacobian, starts)."""

import numpy as np
import pytest

from spectramap.analysis.fitting_models import peak_profile
from spectramap.analysis.one_d_peak_fitting import (
    _baseline_axis,
    _baseline_start,
    _baseline_values,
    _evaluate_model,
    _jacobian,
    _peak_order,
    _signed_height,
    _stride,
    split_peak_center_sets,
)
from spectramap.core.one_d_models import OneDPeakResult

MODELS = ["Gaussian", "Lorentzian", "Pseudo-Voigt"]
BASELINES = ["None", "Constant", "Linear", "Polynomial degree 2"]
BASELINE_COEFFICIENTS = {
    "None": [],
    "Constant": [2.0],
    "Linear": [2.0, -1.5],
    "Polynomial degree 2": [2.0, -1.5, 0.8],
}


def build_parameters(model, baseline, peak_count):
    """Peaks (centre, height, fwhm[, mixing]) followed by baseline coefficients."""
    centers = [30.0, 55.0, 80.0]
    heights = [10.0, -6.0, 4.0]
    widths = [8.0, 5.0, 12.0]
    parameters = []

    for index in range(peak_count):
        parameters += [centers[index], heights[index], widths[index]]

        if model == "Pseudo-Voigt":
            parameters.append(0.3 + 0.2 * index)

    return np.array(parameters + BASELINE_COEFFICIENTS[baseline])


class TestStrideAndAxis:
    @pytest.mark.parametrize("model, stride", [("Gaussian", 3), ("Lorentzian", 3), ("Pseudo-Voigt", 4)])
    def test_parameters_per_peak(self, model, stride):
        assert _stride(model) == stride

    def test_baseline_axis_is_the_centre_and_half_span(self):
        assert _baseline_axis(np.array([10.0, 20.0, 30.0])) == (20.0, 10.0)

    def test_baseline_axis_never_has_zero_span(self):
        centre, half = _baseline_axis(np.array([5.0, 5.0]))

        assert centre == 5.0
        assert half > 0.0


class TestBaselineValues:
    X = np.array([0.0, 5.0, 10.0])

    def test_none(self):
        assert _baseline_values(self.X, [], "None", 5.0, 5.0).tolist() == [0.0, 0.0, 0.0]

    def test_constant(self):
        assert _baseline_values(self.X, [4.0], "Constant", 5.0, 5.0).tolist() == [4.0, 4.0, 4.0]

    def test_linear_runs_from_minus_one_to_one_across_the_range(self):
        values = _baseline_values(self.X, [2.0, 3.0], "Linear", 5.0, 5.0)

        assert values.tolist() == [-1.0, 2.0, 5.0]

    def test_quadratic(self):
        values = _baseline_values(self.X, [1.0, 2.0, 3.0], "Polynomial degree 2", 5.0, 5.0)

        assert values.tolist() == [2.0, 1.0, 6.0]

    def test_unsupported_mode(self):
        with pytest.raises(ValueError, match="Unsupported baseline mode"):
            _baseline_values(self.X, [1.0], "Cubic", 5.0, 5.0)


class TestEvaluateModel:
    X = np.linspace(0.0, 100.0, 201)

    @pytest.mark.parametrize("model", MODELS)
    def test_one_peak_without_baseline_is_the_peak_profile(self, model):
        parameters = [50.0, 7.0, 6.0] + ([0.4] if model == "Pseudo-Voigt" else [])

        y = _evaluate_model(self.X, parameters, model, "None", 1, 50.0, 50.0)

        mixing = 0.4 if model == "Pseudo-Voigt" else 0.5
        assert y == pytest.approx(peak_profile(self.X, model, 50.0, 7.0, 6.0, mixing))

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("baseline", BASELINES)
    def test_peaks_and_baseline_add_up(self, model, baseline):
        parameters = build_parameters(model, baseline, 2)
        stride = _stride(model)
        x0, half = _baseline_axis(self.X)

        expected = _baseline_values(self.X, parameters[2 * stride:], baseline, x0, half)

        for index in range(2):
            offset = index * stride
            mixing = parameters[offset + 3] if stride == 4 else 0.5
            expected = expected + peak_profile(
                self.X, model, parameters[offset], parameters[offset + 1],
                parameters[offset + 2], mixing)

        y = _evaluate_model(self.X, parameters, model, baseline, 2, x0, half)

        assert y == pytest.approx(expected)

    def test_a_negative_height_makes_a_dip(self):
        y = _evaluate_model(self.X, [50.0, -5.0, 6.0], "Gaussian", "None", 1, 50.0, 50.0)

        assert y.min() == pytest.approx(-5.0)


class TestJacobian:
    X = np.linspace(0.0, 100.0, 151)

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("baseline", BASELINES)
    @pytest.mark.parametrize("peak_count", [1, 2, 3])
    def test_matches_numerical_derivatives(self, model, baseline, peak_count):
        parameters = build_parameters(model, baseline, peak_count)
        x0, half = _baseline_axis(self.X)

        analytical = _jacobian(self.X, parameters, model, baseline, peak_count, x0, half)

        numerical = np.zeros_like(analytical)

        for column in range(parameters.size):
            step = 1e-6 * max(1.0, abs(parameters[column]))
            upper, lower = parameters.copy(), parameters.copy()
            upper[column] += step
            lower[column] -= step
            numerical[:, column] = (
                _evaluate_model(self.X, upper, model, baseline, peak_count, x0, half)
                - _evaluate_model(self.X, lower, model, baseline, peak_count, x0, half)
            ) / (2 * step)

        assert analytical == pytest.approx(numerical, rel=1e-4, abs=1e-6)

    @pytest.mark.parametrize("model", MODELS)
    def test_shape_has_one_column_per_parameter(self, model):
        parameters = build_parameters(model, "Linear", 2)
        x0, half = _baseline_axis(self.X)

        matrix = _jacobian(self.X, parameters, model, "Linear", 2, x0, half)

        assert matrix.shape == (self.X.size, parameters.size)

    def test_baseline_columns(self):
        parameters = build_parameters("Gaussian", "Polynomial degree 2", 1)
        x0, half = _baseline_axis(self.X)
        u = (self.X - x0) / half

        matrix = _jacobian(self.X, parameters, "Gaussian", "Polynomial degree 2", 1, x0, half)

        assert matrix[:, 3] == pytest.approx(1.0)
        assert matrix[:, 4] == pytest.approx(u)
        assert matrix[:, 5] == pytest.approx(u ** 2)

    def test_height_column_is_the_unit_peak_shape(self):
        parameters = np.array([50.0, 9.0, 6.0])
        x0, half = _baseline_axis(self.X)

        matrix = _jacobian(self.X, parameters, "Lorentzian", "None", 1, x0, half)

        assert matrix[:, 1] == pytest.approx(peak_profile(self.X, "Lorentzian", 50.0, 1.0, 6.0))


class TestPeakOrder:
    def test_peaks_are_listed_left_to_right_and_the_baseline_stays_last(self):
        parameters = np.array([30.0, 1, 1, 10.0, 2, 2, 20.0, 3, 3, 99.0])

        order = _peak_order(parameters, 3, 3)

        assert order.tolist() == [3, 4, 5, 6, 7, 8, 0, 1, 2, 9]

    def test_pseudo_voigt_blocks_have_four_values(self):
        parameters = np.array([50.0, 1, 1, 0.5, 20.0, 2, 2, 0.1, 7.0, 8.0])

        order = _peak_order(parameters, 2, 4)

        assert order.tolist() == [4, 5, 6, 7, 0, 1, 2, 3, 8, 9]

    def test_already_ordered_peaks_stay_put(self):
        parameters = np.array([10.0, 1, 1, 20.0, 2, 2, 5.0])

        assert _peak_order(parameters, 2, 3).tolist() == list(range(7))


class TestSignedHeight:
    Y = np.array([2.0, 3.0, 9.0, 4.0, 1.0])

    def test_positive_peaks_are_measured_above_the_lowest_point(self):
        assert _signed_height(self.Y, 2, "Positive only") == 8.0

    def test_dips_are_measured_below_the_highest_point(self):
        assert _signed_height(self.Y, 4, "Negative only") == -8.0

    def test_the_height_never_collapses_to_zero(self):
        assert _signed_height(self.Y, 4, "Positive only") > 0.0
        assert _signed_height(self.Y, 2, "Negative only") < 0.0

    def test_both_directions_choose_the_sign_from_the_median(self):
        assert _signed_height(self.Y, 2, "Positive and negative") == 8.0
        assert _signed_height(self.Y, 4, "Positive and negative") == -8.0


class TestBaselineStart:
    X = np.linspace(0.0, 100.0, 101)

    def test_none(self):
        assert _baseline_start(self.X, np.zeros(101), "None", "Positive only", 50.0, 50.0) == []

    @pytest.mark.parametrize("direction, expected", [
        ("Positive only", 1.0),
        ("Negative only", 9.0),
    ])
    def test_constant_level_depends_on_the_direction(self, direction, expected):
        y = np.full(101, 5.0)
        y[10], y[90] = 1.0, 9.0

        assert _baseline_start(self.X, y, "Constant", direction, 50.0, 50.0) == [expected]

    def test_constant_level_for_both_directions_is_the_edge_median(self):
        y = np.full(101, 5.0)
        y[50] = 100.0

        assert _baseline_start(self.X, y, "Constant", "Positive and negative", 50.0, 50.0) == [5.0]

    def test_linear_start_recovers_a_straight_edge(self):
        u = (self.X - 50.0) / 50.0

        start = _baseline_start(self.X, 2.0 + 3.0 * u, "Linear", "Positive only", 50.0, 50.0)

        assert start == pytest.approx([2.0, 3.0])

    def test_quadratic_start_recovers_the_coefficients_in_order(self):
        u = (self.X - 50.0) / 50.0

        start = _baseline_start(
            self.X, 1.0 + 2.0 * u + 3.0 * u ** 2, "Polynomial degree 2", "Positive only", 50.0, 50.0)

        assert start == pytest.approx([1.0, 2.0, 3.0])


class TestSplitPeakCenterSets:
    X = np.linspace(0.0, 100.0, 101)

    def peaks(self, *pairs):
        return [OneDPeakResult(peak_number=i + 1, center=c, fwhm=w) for i, (c, w) in enumerate(pairs)]

    def test_one_peak_split_into_two(self):
        sets = split_peak_center_sets(self.peaks((50.0, 10.0)), self.X, 2)

        assert sets == [[48.0, 52.0], [46.5, 53.5], [45.0, 55.0], [43.0, 57.0]]

    def test_the_broadest_peak_is_the_one_split(self):
        sets = split_peak_center_sets(self.peaks((20.0, 3.0), (60.0, 10.0)), self.X, 3)

        assert all(20.0 in centers for centers in sets)
        assert sets[0] == [20.0, 58.0, 62.0]
        assert all(centers == sorted(centers) for centers in sets)

    def test_centres_are_kept_inside_the_axis(self):
        sets = split_peak_center_sets(self.peaks((1.0, 10.0)), self.X, 2)

        assert sets[0][0] == 0.0
        assert all(0.0 <= value <= 100.0 for centers in sets for value in centers)

    def test_a_target_count_that_does_not_fit_gives_nothing(self):
        assert split_peak_center_sets(self.peaks((20.0, 3.0), (60.0, 10.0)), self.X, 2) == []

    def test_nothing_to_split(self):
        assert split_peak_center_sets([], self.X, 2) == []
        assert split_peak_center_sets(self.peaks((50.0, 10.0)), self.X, 1) == []
        assert split_peak_center_sets(self.peaks((50.0, 10.0)), np.array([1.0]), 2) == []

    def test_peaks_without_a_usable_width_are_skipped(self):
        broken = [OneDPeakResult(peak_number=1, center=None, fwhm=5.0),
                  OneDPeakResult(peak_number=2, center=50.0, fwhm=0.0),
                  OneDPeakResult(peak_number=3, center=np.nan, fwhm=5.0)]

        assert split_peak_center_sets(broken, self.X, 2) == []
