# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Peak width calculation: validation and the pseudo-Voigt search."""

import numpy as np
import pytest

from spectramap.analysis import fitting_models
from spectramap.analysis.fitting_models import calculate_fwhm

PSEUDO_VOIGT = dict(amplitude=1.0, center=0.0, gaussian_width=1.0, lorentzian_width=1.0, mixing_parameter=0.5, baseline=0.0)


class TestSimpleModels:
    @pytest.mark.parametrize("model", ["Gaussian", "Lorentzian"])
    def test_the_fitted_width_is_returned(self, model):
        assert calculate_fwhm({"fwhm": 2.5}, model) == 2.5

    @pytest.mark.parametrize("value", [0.0, -1.0])
    def test_the_width_must_be_positive(self, value):
        with pytest.raises(ValueError, match="FWHM must be positive"):
            calculate_fwhm({"fwhm": value}, "Gaussian")

    def test_unknown_models(self):
        with pytest.raises(ValueError, match="Unknown fitting model: Voigt"):
            calculate_fwhm({"fwhm": 1.0}, "Voigt")


class TestPseudoVoigt:
    def test_a_normal_peak_has_a_positive_finite_width(self):
        width = calculate_fwhm(PSEUDO_VOIGT, "Pseudo-Voigt")

        assert np.isfinite(width) and width > 0.0

    def test_the_width_does_not_depend_on_the_peak_position_or_baseline(self):
        moved = dict(PSEUDO_VOIGT, center=40.0, baseline=7.0)

        assert calculate_fwhm(moved, "Pseudo-Voigt") == pytest.approx(calculate_fwhm(PSEUDO_VOIGT, "Pseudo-Voigt"), rel=1e-3)

    @pytest.mark.parametrize("change, message", [
        (dict(amplitude=0.0), "amplitude must be positive"),
        (dict(amplitude=-2.0), "amplitude must be positive"),
        (dict(gaussian_width=0.0), "Gaussian width must be positive"),
        (dict(lorentzian_width=-1.0), "Lorentzian width must be positive"),
    ])
    def test_invalid_parameters(self, change, message):
        with pytest.raises(ValueError, match=message):
            calculate_fwhm(dict(PSEUDO_VOIGT, **change), "Pseudo-Voigt")

    def test_a_peak_narrower_than_the_sampling_step_cannot_be_measured(self):
        narrow = dict(PSEUDO_VOIGT, gaussian_width=1e-6, lorentzian_width=1.0, mixing_parameter=0.0)

        with pytest.raises(ValueError, match="Could not determine pseudo-Voigt FWHM"):
            calculate_fwhm(narrow, "Pseudo-Voigt")

    def test_a_degenerate_interpolation_is_refused(self, monkeypatch):
        monkeypatch.setattr(fitting_models.np, "interp", lambda *args, **kwargs: 1.0)

        with pytest.raises(ValueError, match="Pseudo-Voigt FWHM must be positive"):
            calculate_fwhm(PSEUDO_VOIGT, "Pseudo-Voigt")
