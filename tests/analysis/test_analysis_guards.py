# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Guard branches of the analysis helpers (statistics, runs test, sign choice, errors, baselines)."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis import peak_evidence, spectrum_fitter, two_d_deconvolution
from spectramap.analysis.fit_statistics import calculate_reduced_chi_squared
from spectramap.analysis.one_d_model_selection import runs_test_z
from spectramap.analysis.spectrum_fitter import (
    _area_error,
    _baseline_initial_values,
    _parameter_errors,
    _parameter_names,
    _select_sign,
)
from spectramap.analysis.two_d_deconvolution import _component_errors


class TestReducedChiSquared:
    def test_unit_residuals_and_unit_uncertainties(self):
        value = calculate_reduced_chi_squared([2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0], 2, uncertainties=[1.0] * 4)

        assert value == pytest.approx(2.0)

    def test_without_uncertainties_the_result_is_undefined(self):
        assert np.isnan(calculate_reduced_chi_squared([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1))

    @pytest.mark.parametrize("parameters", [3, 4, 10])
    def test_no_degrees_of_freedom_left(self, parameters):
        assert np.isnan(calculate_reduced_chi_squared([1.0, 2.0, 3.0], [1.1, 2.1, 3.1], parameters, uncertainties=[0.1] * 3))


class TestRunsTest:
    @pytest.mark.parametrize("residual", [[1.0, -1.0], [-2.0, 3.0], None, [1.0, 2.0, 3.0], [-1.0, -2.0]])
    def test_undefined_cases(self, residual):
        assert runs_test_z(residual) is None


class TestFlanksCheck:
    def test_spectra_without_a_finite_peak_statistic_never_pass(self):
        cls = next(c for c in vars(peak_evidence).values()
                   if inspect.isclass(c) and c.__module__ == peak_evidence.__name__ and "_flanks_ok" in vars(c))
        fake = SimpleNamespace(n_points=5, description=[])

        result = vars(cls)["_flanks_ok"](fake, np.zeros((2, 5)), [0, 0], [1.0, 1.0], np.array([np.nan, np.inf]))

        assert result.tolist() == [False, False]


class TestSelectSign:
    x = np.linspace(0.0, 10.0, 101)

    def spectrum(self, up=0.0, down=0.0):
        y = np.zeros_like(self.x)
        y[np.argmin(np.abs(self.x - 5.0))] = up
        y[np.argmin(np.abs(self.x - 5.5))] = -down
        return y

    def test_single_direction_settings_decide_directly(self):
        assert _select_sign(self.x, self.spectrum(), "Positive only", {}, None) == 1
        assert _select_sign(self.x, self.spectrum(), "Negative only", {}, None) == -1

    @pytest.mark.parametrize("amplitude, expected", [(2.0, 1), (-0.5, -1)])
    def test_a_fixed_amplitude_fixes_the_sign(self, amplitude, expected):
        settings = {"fixed_parameters": {"amplitude": amplitude}}

        assert _select_sign(self.x, self.spectrum(), "Positive and negative", settings, None) == expected

    def test_near_a_target_the_larger_excursion_wins(self):
        assert _select_sign(self.x, self.spectrum(up=3.0, down=1.0), "Positive and negative", {}, 5.0) == 1
        assert _select_sign(self.x, self.spectrum(up=1.0, down=3.0), "Positive and negative", {}, 5.0) == -1

    def test_a_target_outside_the_data_defaults_to_a_peak(self):
        assert _select_sign(self.x, self.spectrum(down=5.0), "Positive and negative", {}, 500.0) == 1

    def test_without_a_target_the_more_prominent_direction_wins(self, monkeypatch):
        monkeypatch.setattr(spectrum_fitter, "detect_primary_peak", lambda x, y, settings: {"prominence": float(np.max(y) - np.median(y))})

        assert _select_sign(self.x, self.spectrum(up=1.0, down=4.0), "Positive and negative", {}, None) == -1
        assert _select_sign(self.x, self.spectrum(up=4.0, down=1.0), "Positive and negative", {}, None) == 1

    def test_a_direction_that_finds_no_peak_is_skipped(self, monkeypatch):
        def only_dips(x, y, settings):
            if np.max(y) > 2.0:
                raise ValueError("no peak")
            return {"prominence": 1.0}

        monkeypatch.setattr(spectrum_fitter, "detect_primary_peak", only_dips)

        assert _select_sign(self.x, self.spectrum(up=5.0, down=1.0), "Positive and negative", {}, None) == -1

    def test_without_any_peak_the_sign_defaults_to_positive(self, monkeypatch):
        def nothing(x, y, settings):
            raise ValueError("no peak")

        monkeypatch.setattr(spectrum_fitter, "detect_primary_peak", nothing)

        assert _select_sign(self.x, self.spectrum(), "Positive and negative", {}, None) == 1


class TestFitterErrorHelpers:
    def test_a_covariance_of_the_wrong_shape_gives_no_errors(self):
        for covariance in (np.zeros((2, 2)), np.zeros((2, 3)), np.zeros(4)):
            errors = _parameter_errors(covariance, "Gaussian", "None")

            assert errors == {"center": None, "amplitude": None, "fwhm": None, "mixing": None}

    def test_the_area_error_needs_a_matching_covariance(self):
        for covariance in (np.zeros((2, 2)), np.zeros((3, 4)), np.zeros(3)):
            assert _area_error(covariance, "Gaussian", "None", {}) is None

    def test_a_non_finite_covariance_block_gives_no_area_error(self):
        size = len(_parameter_names("Gaussian", "None"))

        assert _area_error(np.full((size, size), np.nan), "Gaussian", "None", {}) is None


class TestQuadraticBaseline:
    def test_a_curved_background_is_estimated_from_the_edges(self):
        x = np.linspace(-10.0, 10.0, 101)
        y = 2.0 + 0.5 * x + 0.1 * x**2

        values = _baseline_initial_values(x, y, 0.0, "Polynomial degree 2")

        assert set(values) == {"baseline", "baseline_slope", "baseline_curvature"}
        assert all(np.isfinite(v) for v in values.values()) and values["baseline_curvature"] > 0.0

    def test_no_baseline_means_no_values(self):
        assert _baseline_initial_values(np.arange(10.0), np.arange(10.0), 5.0, "None") == {}


class TestComponentErrors:
    components = [object(), object()]

    def test_errors_are_assigned_to_their_components(self):
        names = ["c0_center", "c1_amplitude", "c1_fwhm"]

        result = _component_errors(names, np.diag([4.0, 9.0, 16.0]), self.components)

        assert result[0]["center"] == 2.0 and result[1]["amplitude"] == 3.0 and result[1]["fwhm"] == 4.0
        assert result[0]["fwhm"] is None and result[1]["center"] is None

    def test_unrelated_names_and_keys_are_ignored(self):
        names = ["c0_area", "baseline", "c0_center", "x1_center"]

        result = _component_errors(names, np.diag([1.0, 1.0, 25.0, 1.0]), self.components)

        assert result[0]["center"] == 5.0 and result[0]["area"] is None and result[1]["center"] is None

    def test_a_parameter_of_a_component_that_does_not_exist_is_ignored(self):
        names = ["c0_center", "c5_center"]

        result = _component_errors(names, np.diag([4.0, 9.0]), self.components)

        assert len(result) == 2 and result[0]["center"] == 2.0

    def test_negative_or_missing_variances_stay_unknown(self):
        names = ["c0_center", "c0_fwhm", "c1_center"]

        result = _component_errors(names, np.diag([-1.0, np.nan, 1.0]), self.components)

        assert result[0]["center"] is None and result[0]["fwhm"] is None and result[1]["center"] == 1.0

    def test_unpacked_values_for_fewer_components_are_tolerated(self):
        names = ["c0_center"]

        with_empty = _component_errors(names, np.diag([4.0]), self.components, unpacked=[])
        plain = _component_errors(names, np.diag([4.0]), self.components)

        assert with_empty == plain
