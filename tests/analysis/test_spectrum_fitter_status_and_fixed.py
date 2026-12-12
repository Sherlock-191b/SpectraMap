# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Status classification wrapper and fixed parameters of the local fit."""

import numpy as np
import pytest

from spectramap.analysis import spectrum_fitter
from spectramap.analysis.spectrum_fitter import _baseline_initial_values, _classify_status, _fit_local_model


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "valid"


class TestClassifyStatus:
    parameters = {"peak_amplitude": 2.0, "peak_intensity": 5.0, "peak_area": 8.0, "fwhm": 1.5, "peak_position": 3.0}

    @pytest.fixture
    def recorder(self, monkeypatch):
        recorder = Recorder()
        monkeypatch.setattr(spectrum_fitter, "classify_fit_status", recorder)
        return recorder

    def test_the_direction_is_passed_when_the_classifier_accepts_it(self, recorder, monkeypatch):
        monkeypatch.setattr(spectrum_fitter, "_CLASSIFY_ACCEPTS_DIRECTION", True)

        status = _classify_status(self.parameters, {"snr": 9.0}, {"minimum": 1}, "Negative only", -1)

        (parameters, metrics, settings), kwargs = recorder.calls[0]
        assert status == "valid" and kwargs == {"direction": "Negative only"}
        assert parameters["peak_amplitude"] == -2.0 and parameters["peak_area"] == -8.0 and parameters["peak_intensity"] == -5.0
        assert parameters["fwhm"] == 1.5 and metrics == {"snr": 9.0} and settings == {"minimum": 1, "peak_direction": "Negative only"}

    def test_older_classifiers_without_a_direction_argument_are_called_without_it(self, recorder, monkeypatch):
        monkeypatch.setattr(spectrum_fitter, "_CLASSIFY_ACCEPTS_DIRECTION", False)

        _classify_status(self.parameters, {}, {}, "Positive only", 1)

        (parameters, _metrics, settings), kwargs = recorder.calls[0]
        assert kwargs == {} and parameters["peak_amplitude"] == 2.0 and settings["peak_direction"] == "Positive only"

    def test_the_inputs_are_not_modified_and_missing_values_are_skipped(self, recorder):
        parameters = {"peak_amplitude": 2.0, "peak_area": None}
        settings = {"a": 1}

        _classify_status(parameters, {}, settings, "Negative only", -1)

        assert parameters == {"peak_amplitude": 2.0, "peak_area": None} and settings == {"a": 1}
        assert recorder.calls[0][0][0] == {"peak_amplitude": -2.0, "peak_area": None}


class TestFixedParametersOfTheLocalFit:
    x = np.linspace(-10.0, 10.0, 201)

    def gaussian(self):
        return 1.0 + 5.0 * np.exp(-4.0 * np.log(2.0) * (self.x / 3.0) ** 2)

    def lorentzian(self):
        return 1.0 + 5.0 / (1.0 + 4.0 * (self.x / 3.0) ** 2)

    def test_names_that_are_not_peak_parameters_are_ignored(self):
        optimized, fitted, covariance = _fit_local_model(
            self.x, self.gaussian(), "Gaussian", "Linear", 0.0, 3.0, fixed_parameters={"bogus": 1.0, "baseline": 9.0})

        assert "bogus" not in optimized and abs(optimized["center"]) < 0.05
        assert optimized["baseline"] == pytest.approx(1.0, abs=0.2) and fitted.shape == self.x.shape

    @pytest.mark.parametrize("requested, used, data", [(1.7, 1.0, "lorentzian"), (-0.5, 0.0, "gaussian")])
    def test_a_fixed_mixing_is_limited_to_the_valid_range(self, requested, used, data):
        optimized, _fitted, covariance = _fit_local_model(
            self.x, getattr(self, data)(), "Pseudo-Voigt", "Linear", 0.0, 3.0, fixed_parameters={"mixing": requested})

        assert optimized["mixing"] == used
        index = list(optimized).index("mixing")
        assert covariance[index, index] == 0.0

    def test_a_fixed_center_is_kept_exactly(self):
        optimized, _fitted, _covariance = _fit_local_model(
            self.x, self.gaussian(), "Gaussian", "Linear", 0.0, 3.0, fixed_parameters={"center": 0.25})

        assert optimized["center"] == 0.25


class TestUnknownBaselineGuess:
    def test_an_unknown_baseline_type_is_refused(self):
        x = np.linspace(-10.0, 10.0, 101)

        with pytest.raises(ValueError, match="Unknown baseline type: Cubic"):
            _baseline_initial_values(x, np.zeros_like(x), 0.0, "Cubic")
