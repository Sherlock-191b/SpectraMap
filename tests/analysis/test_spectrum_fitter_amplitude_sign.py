# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""A fitted peak whose amplitude is not positive is rejected as no peak."""

import numpy as np
import pytest

from spectramap.analysis import spectrum_fitter as module
from spectramap.analysis.spectrum_fitter import fit_single_spectrum

X = np.linspace(0.0, 100.0, 401)
Y = 1.0 + 5.0 * np.exp(-4.0 * np.log(2.0) * ((X - 50.0) / 8.0) ** 2) + np.random.default_rng(1).normal(0.0, 0.02, X.size)


class TestNonPositiveAmplitude:
    @pytest.mark.parametrize("amplitude", [0.0, -2.0])
    def test_a_fitted_amplitude_of_zero_or_wrong_sign_means_no_peak(self, monkeypatch, amplitude):
        original = module._extract_parameters

        def with_amplitude(*args, **kwargs):
            parameters = original(*args, **kwargs)
            parameters["peak_amplitude"] = amplitude
            return parameters

        monkeypatch.setattr(module, "_extract_parameters", with_amplitude)

        result = fit_single_spectrum(X, Y, "Gaussian")

        assert result.fit_status == "no_peak"
        assert "wrong sign or is zero" in result.error_message
