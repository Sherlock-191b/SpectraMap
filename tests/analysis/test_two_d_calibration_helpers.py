# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Input checks and local centre refinement of the calibration helpers."""

import numpy as np
import pytest

from spectramap.analysis.two_d_calibration import _fit_local_center, _validate_spectrum


class TestValidateSpectrum:
    def test_valid_data_is_returned_as_flat_float_arrays(self):
        x, y = _validate_spectrum([[1, 2, 3, 4, 5]], [5, 4, 3, 2, 1])

        assert x.dtype == float and x.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0] and y.tolist() == [5.0, 4.0, 3.0, 2.0, 1.0]

    def test_a_decreasing_axis_is_reversed_together_with_the_signal(self):
        x, y = _validate_spectrum([5, 4, 3, 2, 1], [10, 20, 30, 40, 50])

        assert x.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0] and y.tolist() == [50.0, 40.0, 30.0, 20.0, 10.0]

    @pytest.mark.parametrize("x, y, message", [
        ([1, 2, 3, 4, 5], [1, 2, 3], "equal length"),
        ([1, 2, 3, 4], [1, 2, 3, 4], "At least five points"),
        ([1, 2, np.nan, 4, 5], [1, 2, 3, 4, 5], "X values must be finite"),
        ([1, 2, 3, 4, 5], [1, 2, np.inf, 4, 5], "Y values must be finite"),
        ([1, 2, 2, 4, 5], [1, 2, 3, 4, 5], "strictly monotonic"),
        ([1, 3, 2, 4, 5], [1, 2, 3, 4, 5], "strictly monotonic"),
    ])
    def test_invalid_spectra(self, x, y, message):
        with pytest.raises(ValueError, match=message):
            _validate_spectrum(x, y)


class TestFitLocalCenter:
    x = np.linspace(0.0, 10.0, 101)

    def test_a_parabolic_top_is_refined_between_the_samples(self):
        y = -(self.x - 5.03) ** 2

        centre = _fit_local_center(self.x, y, 50)

        assert centre == pytest.approx(5.03, abs=1e-6)

    def test_peaks_at_the_edges_still_use_a_full_window(self):
        y = -(self.x - 0.04) ** 2

        assert _fit_local_center(self.x, y, 0) == pytest.approx(0.04, abs=1e-6)

    def test_an_index_beyond_the_spectrum_cannot_be_refined(self):
        with pytest.raises(IndexError):
            _fit_local_center(self.x, np.zeros(101), 500)
