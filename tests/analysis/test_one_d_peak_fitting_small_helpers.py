# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Small helpers of the 1D multi-peak fitter: areas, baseline axis, residual peak seeds, start sets."""

import numpy as np
import pytest

from spectramap.analysis.one_d_peak_fitting import (
    _baseline_axis,
    _baseline_from_parameters,
    _diverse_parameter_starts,
    _peak_area,
    _residual_peak_indices,
)


class TestPeakArea:
    def test_gaussian_area_from_height_and_fwhm(self):
        assert _peak_area(2.0, 3.0, "Gaussian") == pytest.approx(2.0 * 3.0 * np.sqrt(np.pi / (4.0 * np.log(2.0))), rel=1e-6)

    def test_lorentzian_area_from_height_and_fwhm(self):
        assert _peak_area(2.0, 3.0, "Lorentzian") == pytest.approx(np.pi / 2.0 * 2.0 * 3.0, rel=1e-6)

    def test_an_area_that_cannot_be_calculated_is_nan(self):
        assert np.isnan(_peak_area(2.0, 3.0, "NoSuchModel"))


class TestBaselineFromParameters:
    def test_the_axis_is_derived_from_the_data_when_not_given(self):
        x = np.linspace(100.0, 200.0, 11)
        parameters = [1.0, 150.0, 10.0]
        x0, half = _baseline_axis(x)

        derived = _baseline_from_parameters(x, parameters, "None", 1)
        explicit = _baseline_from_parameters(x, parameters, "None", 1, x0=x0, half=half)

        assert derived.shape == x.shape and np.array_equal(derived, explicit)


class TestResidualPeakIndices:
    def test_a_spectrum_too_short_for_the_edge_margin_has_no_seeds(self):
        indices = _residual_peak_indices(np.arange(5.0), np.array([1.0, 2.0, 3.0, 2.0, 1.0]), 2)

        assert indices.size == 0

    def test_two_separated_peaks_are_both_found(self):
        x = np.arange(100.0)
        y = np.exp(-(((x - 30.0) / 3.0) ** 2)) + 0.8 * np.exp(-(((x - 70.0) / 3.0) ** 2))

        indices = _residual_peak_indices(x, y, 2)

        assert sorted(indices.tolist()) == pytest.approx([30, 70], abs=1)

    def test_at_most_the_requested_number_of_seeds(self):
        x = np.arange(100.0)
        y = np.exp(-(((x - 30.0) / 3.0) ** 2)) + 0.8 * np.exp(-(((x - 70.0) / 3.0) ** 2))

        assert _residual_peak_indices(x, y, 1).size == 1


class TestDiverseParameterStarts:
    x = np.linspace(0.0, 10.0, 101)

    def test_starts_of_different_lengths_are_never_duplicates(self):
        starts = [np.array([1.0, 5.0, 2.0]), np.array([1.0, 5.0, 2.0, 0.5])]

        result = _diverse_parameter_starts(starts, self.x, np.zeros_like(self.x))

        assert sorted(item.size for item in result) == [3, 4]
