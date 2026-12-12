# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""End-to-end paths of fit_single_spectrum that the earlier tests did not exercise."""

import numpy as np
import pytest

from spectramap.analysis.spectrum_fitter import fit_single_spectrum

X = np.linspace(0.0, 100.0, 401)
NOISE = np.random.default_rng(1).normal(0.0, 0.02, X.size)


def gaussian(centre=50.0, height=5.0, fwhm=8.0):
    return height * np.exp(-4.0 * np.log(2.0) * ((X - centre) / fwhm) ** 2)


class TestFitSingleSpectrumPaths:
    def test_the_fitted_curve_can_be_switched_off(self):
        y = 1.0 + gaussian() + NOISE

        result = fit_single_spectrum(X, y, "Gaussian", {"return_fitted_curve": False})

        assert result.fit_status != "fit_failed"
        assert result.fitted_curve is None
        assert result.peak_position == pytest.approx(50.0, abs=0.3)
        assert result.fwhm == pytest.approx(8.0, abs=0.5)

    def test_the_fitted_curve_is_returned_by_default(self):
        result = fit_single_spectrum(X, 1.0 + gaussian() + NOISE, "Gaussian")

        assert result.fitted_curve.shape == X.shape
        assert np.isfinite(result.fitted_curve).any()

    def test_fast_mode_uses_the_supplied_seed_including_the_mixing(self):
        settings = {
            "fast_mode": True,
            "initial_fwhm": 8.0,
            "initial_peak_position": 50.0,
            "initial_mixing": 0.4,
        }

        result = fit_single_spectrum(X, 1.0 + gaussian() + NOISE, "Pseudo-Voigt", settings)

        assert result.fit_status != "fit_failed"
        assert result.peak_position == pytest.approx(50.0, abs=0.3)
        assert result.mixing is not None and 0.0 <= result.mixing <= 1.0

    def test_a_dip_at_the_target_is_not_accepted_as_a_positive_peak(self):
        y = 5.0 - gaussian(height=4.0) + NOISE

        result = fit_single_spectrum(X, y, "Gaussian", {"target_peak_position": 50.0})

        assert result.fit_status == "no_peak"
        assert result.error_message
