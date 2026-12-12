# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Warnings about unreliable 1D fits."""

import math
from types import SimpleNamespace

import numpy as np

import pytest

from spectramap.analysis.one_d_fit_review import review_fit


def _fit(r_squared=0.99, status="valid", rmse=20.0, peaks=((10.0, 0.5, 1000.0),)):
    return SimpleNamespace(
        selection_status=status,
        r_squared=r_squared,
        rmse=rmse,
        peak_results=[SimpleNamespace(fwhm=w, fwhm_error=e, height=h) for w, e, h in peaks],
    )


class TestReview:
    def test_a_good_fit_has_no_warnings(self):
        assert review_fit(_fit()) == []

    @pytest.mark.parametrize(
        "r_squared, rmse, width, width_error, height",
        [
            (0.965, 22.03, 6.54, 1.08, 309.0),
            (0.973, 367.1, 7.27, 1.05, 6074.0),
            (0.948, 23.03, 10.76, 0.74, 437.0),
            (0.970, 16.09, 10.24, 0.53, 416.0),
            (0.988, 138.1, 3.15, 0.16, 4629.0),
        ],
    )
    def test_the_accepted_real_fits_raise_nothing(self, r_squared, rmse, width, width_error, height):
        assert review_fit(_fit(r_squared, "valid", rmse, ((width, width_error, height),))) == []

    def test_the_poor_real_fit_of_a_missing_line_raises_all_three(self):
        messages = review_fit(_fit(0.382, "valid", 23.49, ((6.06, 2.69, 89.7),)))

        assert messages == [
            "R squared 0.382 is below 0.85.",
            "Peak 1: the FWHM uncertainty is 44% of the width.",
            "Peak 1: the height is 3.8 times the noise level, below 5.",
        ]

    def test_an_invalid_fit_is_named(self):
        assert review_fit(_fit(status="invalid"))[0] == "The fit is classified as invalid."

    def test_missing_numbers_raise_nothing(self):
        fit = _fit(r_squared=math.nan, rmse=None, peaks=((None, None, None), (0.0, 1.0, -3.0)))

        assert review_fit(fit) == []

    def test_a_negative_peak_is_judged_by_its_size(self):
        messages = review_fit(_fit(peaks=((10.0, 0.5, -50.0),)))

        assert messages == ["Peak 1: the height is 2.5 times the noise level, below 5."]

    def test_each_peak_is_numbered(self):
        messages = review_fit(_fit(peaks=((10.0, 0.5, 1000.0), (10.0, 5.0, 1000.0))))

        assert messages == ["Peak 2: the FWHM uncertainty is 50% of the width."]


class TestNoiseLevel:
    def test_a_smooth_misfit_does_not_inflate_the_noise(self):
        generator = np.random.default_rng(1)
        residual = 25.0 * np.sin(np.linspace(0.0, 3.0 * np.pi, 400)) + generator.normal(0.0, 8.0, 400)
        fit = _fit(rmse=float(np.sqrt(np.mean(residual**2))), peaks=((10.0, 0.5, 107.0),))
        fit.residual = residual

        assert review_fit(fit) == []

    def test_a_white_noise_residual_still_flags_a_weak_peak(self):
        fit = _fit(peaks=((10.0, 0.5, 30.0),))
        fit.residual = np.random.default_rng(2).normal(0.0, 8.0, 400)

        messages = review_fit(fit)

        assert len(messages) == 1 and "times the noise level" in messages[0]

    def test_a_residual_that_is_too_short_falls_back_to_the_rmse(self):
        fit = _fit(rmse=20.0, peaks=((10.0, 0.5, 50.0),))
        fit.residual = np.array([1.0, 2.0])

        assert review_fit(fit) == ["Peak 1: the height is 2.5 times the noise level, below 5."]
