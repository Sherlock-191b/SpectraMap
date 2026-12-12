# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D peak-detection entry point and its older-style options."""

import numpy as np
import pytest

from spectramap.analysis.one_d_peak_detection import detect_peaks
from spectramap.core.peaks import DetectedPeak


class TestBasics:
    def test_returns_detected_peak_objects(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 4.0, 10.0), ("gaussian", 70.0, 4.0, 6.0)])

        peaks = detect_peaks(x, y)

        assert all(isinstance(peak, DetectedPeak) for peak in peaks)
        assert [round(peak.x_position) for peak in peaks] == [30, 70]
        assert peaks[0].prominence == pytest.approx(10.0, rel=1e-2)
        assert peaks[0].estimated_fwhm == pytest.approx(4.0, abs=0.3)
        assert peaks[0].peak_id is None
        assert peaks[0].approved

    def test_flat_data(self):
        assert detect_peaks(np.arange(20.0), np.ones(20)) == []

    def test_dips_with_the_negative_direction(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, -9.0)])

        assert detect_peaks(x, y) == []

        peaks = detect_peaks(x, y, direction="Negative only")

        assert len(peaks) == 1
        assert peaks[0].y_position == pytest.approx(-9.0, rel=1e-3)

    def test_index_points_into_the_original_arrays(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 4.0, 5.0), ("gaussian", 60.0, 4.0, 9.0)])
        order = np.random.default_rng(4).permutation(x.size)

        for peak in detect_peaks(x[order], y[order]):
            assert x[order][peak.index] == peak.x_position


class TestOlderOptions:
    @pytest.fixture
    def two_heights(self, make_spectrum):
        return make_spectrum([("gaussian", 30.0, 4.0, 15.0), ("gaussian", 70.0, 4.0, 5.0)])

    def test_minimum_height_is_an_absolute_level(self, two_heights):
        x, y = two_heights

        peaks = detect_peaks(x, y, minimum_height=10.0)

        assert [round(peak.x_position) for peak in peaks] == [30]

    def test_a_height_below_the_data_hides_nothing(self, two_heights):
        x, y = two_heights

        assert len(detect_peaks(x, y, minimum_height=-100.0)) == 2

    def test_a_non_finite_height_is_ignored(self, two_heights):
        x, y = two_heights

        assert len(detect_peaks(x, y, minimum_height=np.nan)) == 2

    def test_minimum_distance_counts_samples(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 1.5, 10.0), ("gaussian", 54.0, 1.5, 6.0)])

        assert len(detect_peaks(x, y, minimum_distance=10)) == 2

        peaks = detect_peaks(x, y, minimum_distance=100)

        assert len(peaks) == 1
        assert peaks[0].x_position == pytest.approx(50.0, abs=0.1)

    def test_minimum_separation_is_in_x_units(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 1.5, 10.0), ("gaussian", 54.0, 1.5, 6.0)])

        assert len(detect_peaks(x, y, minimum_separation=2.0)) == 2
        assert len(detect_peaks(x, y, minimum_separation=6.0)) == 1

    def test_prominence_percent_filters_noise(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)], noise=0.3)

        many = detect_peaks(x, y)
        few = detect_peaks(x, y, minimum_prominence_percent=30.0)

        assert len(many) > 5
        assert len(few) == 1
        assert few[0].x_position == pytest.approx(50.0, abs=0.5)

    def test_minimum_width_and_sharp_noise_options_are_passed_on(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 1.0, 10.0), ("gaussian", 70.0, 8.0, 10.0)])

        assert [round(p.x_position) for p in detect_peaks(x, y, minimum_width=3.0)] == [70]

        x, y = make_spectrum([("gaussian", 30.0, 6.0, 10.0)])
        y[700] += 5.0

        assert len(detect_peaks(x, y)) == 2
        assert len(detect_peaks(x, y, ignore_sharp_noise=True)) == 1


class TestInputChecks:
    def test_unequal_lengths(self):
        with pytest.raises(ValueError, match="equal length"):
            detect_peaks([1, 2, 3], [1, 2])

    def test_too_few_points(self):
        with pytest.raises(ValueError, match="three data points"):
            detect_peaks([1, 2], [1, 2])

    @pytest.mark.parametrize("which", ["x", "y"])
    def test_non_finite_values(self, which):
        x, y = np.arange(5.0), np.arange(5.0)
        (x if which == "x" else y)[1] = np.inf

        with pytest.raises(ValueError, match="finite"):
            detect_peaks(x, y)
