# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Reference-peak search in a raw-axis interval: input checks, rejections and the final range check."""

import numpy as np
import pytest

from spectramap.analysis import two_d_calibration as module
from spectramap.analysis.two_d_calibration import find_reference_peak_in_range

X = np.linspace(0.0, 100.0, 201)
NOISE = np.random.default_rng(0).normal(0.0, 0.01, X.size)


def band(centre, height=10.0, width=2.0):
    return height * np.exp(-(((X - centre) / width) ** 2))


class TestFindReferencePeak:
    def test_a_single_band_is_located(self):
        assert find_reference_peak_in_range(X, band(50.0) + NOISE, 40.0, 60.0) == pytest.approx(50.0, abs=0.1)

    def test_a_decreasing_axis_gives_the_same_centre(self):
        centre = find_reference_peak_in_range(X[::-1], (band(50.0) + NOISE)[::-1], 40.0, 60.0)

        assert centre == pytest.approx(50.0, abs=0.1)

    @pytest.mark.parametrize("lower, upper", [(60.0, 40.0), (50.0, 50.0), (np.nan, 60.0), (40.0, np.inf)])
    def test_the_interval_must_be_finite_and_ordered(self, lower, upper):
        with pytest.raises(ValueError, match="Reference minimum must be finite and less than reference maximum"):
            find_reference_peak_in_range(X, band(50.0), lower, upper)

    @pytest.mark.parametrize("options, message", [
        (dict(minimum_prominence_ratio=1.5), "prominence ratio must lie between 0 and 1"),
        (dict(minimum_prominence_ratio=-0.1), "prominence ratio must lie between 0 and 1"),
        (dict(minimum_reference_snr=0.0), "reference SNR must be positive"),
        (dict(minimum_reference_snr=np.nan), "reference SNR must be positive"),
        (dict(minimum_width_points=0.0), "reference width must be positive"),
        (dict(ambiguity_prominence_ratio=0.0), r"Ambiguity prominence ratio must lie in \(0, 1\]"),
        (dict(ambiguity_prominence_ratio=1.5), r"Ambiguity prominence ratio must lie in \(0, 1\]"),
    ])
    def test_invalid_settings(self, options, message):
        with pytest.raises(ValueError, match=message):
            find_reference_peak_in_range(X, band(50.0) + NOISE, 40.0, 60.0, **options)

    def test_the_interval_needs_at_least_seven_samples(self):
        with pytest.raises(ValueError, match="at least seven spectral samples"):
            find_reference_peak_in_range(X, band(50.0), 49.0, 51.0)

    def test_a_flat_interval_has_no_supported_peak(self):
        with pytest.raises(ValueError, match="No supported reference peak"):
            find_reference_peak_in_range(X, np.zeros_like(X), 40.0, 60.0)

    def test_two_comparable_bands_are_refused(self):
        with pytest.raises(ValueError, match="competing peaks"):
            find_reference_peak_in_range(X, band(45.0) + band(55.0) + NOISE, 40.0, 60.0)

    def test_a_weaker_second_band_does_not_prevent_the_result(self):
        centre = find_reference_peak_in_range(X, band(45.0) + band(55.0, height=2.0) + NOISE, 40.0, 60.0)

        assert centre == pytest.approx(45.0, abs=0.1)

    def test_a_band_at_the_edge_of_the_interval_is_refused(self):
        with pytest.raises(ValueError, match="too close to the search boundary"):
            find_reference_peak_in_range(X, band(41.0) + NOISE, 40.0, 60.0)

    @pytest.mark.parametrize("refined", [1000.0, 39.9, 60.1, np.nan, np.inf])
    def test_a_refined_centre_outside_the_interval_is_refused(self, monkeypatch, refined):
        monkeypatch.setattr(module, "_fit_local_center", lambda x, y, index: refined)

        with pytest.raises(ValueError, match="Refined reference center lies outside the search interval"):
            find_reference_peak_in_range(X, band(50.0) + NOISE, 40.0, 60.0)

    @pytest.mark.parametrize("refined", [40.0, 60.0])
    def test_the_interval_limits_themselves_are_allowed(self, monkeypatch, refined):
        monkeypatch.setattr(module, "_fit_local_center", lambda x, y, index: refined)

        assert find_reference_peak_in_range(X, band(50.0) + NOISE, 40.0, 60.0) == refined
