# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Legacy peak functions, baselines and analytic FWHM/area helpers."""

import numpy as np
import pytest
from scipy.optimize import brentq

from spectramap.analysis.fitting_models import (
    baseline_parameter_names,
    calculate_fwhm,
    calculate_peak_area,
    evaluate_baseline,
    gaussian,
    lorentzian,
    peak_area,
    pseudo_voigt,
)

X = np.linspace(-20.0, 20.0, 4001)


class TestLegacyLineShapes:
    @pytest.mark.parametrize("shape", [lorentzian, gaussian])
    def test_height_and_half_width(self, shape):
        assert shape(10.0, 5.0, 10.0, 4.0, 2.0) == pytest.approx(7.0)
        assert shape([12.0, 8.0], 5.0, 10.0, 4.0, 2.0) == pytest.approx([4.5, 4.5])

    @pytest.mark.parametrize("shape", [lorentzian, gaussian])
    def test_a_zero_width_stays_finite(self, shape):
        values = shape([-1.0, 0.0, 1.0], 5.0, 0.0, 0.0, 1.0)

        assert np.isfinite(values).all() and values[1] == pytest.approx(6.0)

    def test_pseudo_voigt_blends_two_widths_and_adds_the_baseline_once(self):
        gaussian_part = gaussian(X, 4.0, 0.0, 3.0, 0.0)
        lorentzian_part = lorentzian(X, 4.0, 0.0, 5.0, 0.0)

        assert pseudo_voigt(X, 4.0, 0.0, 3.0, 5.0, 0.0, 1.5) == pytest.approx(gaussian_part + 1.5)
        assert pseudo_voigt(X, 4.0, 0.0, 3.0, 5.0, 1.0, 1.5) == pytest.approx(lorentzian_part + 1.5)
        assert pseudo_voigt(X, 4.0, 0.0, 3.0, 5.0, 0.25, 1.5) == pytest.approx(0.75 * gaussian_part + 0.25 * lorentzian_part + 1.5)

    @pytest.mark.parametrize("mixing, expected", [(-2.0, 0.0), (9.0, 1.0)])
    def test_the_mixing_is_limited_to_zero_one(self, mixing, expected):
        assert pseudo_voigt(X, 4.0, 0.0, 3.0, 5.0, mixing, 0.0) == pytest.approx(pseudo_voigt(X, 4.0, 0.0, 3.0, 5.0, expected, 0.0))


class TestBaselines:
    X = np.array([8.0, 10.0, 12.0])

    def test_none_and_constant(self):
        assert evaluate_baseline(self.X, 10.0, "None", baseline=5.0).tolist() == [0.0, 0.0, 0.0]
        assert evaluate_baseline(self.X, 10.0, "Constant", baseline=5.0).tolist() == [5.0, 5.0, 5.0]

    def test_linear_and_quadratic_are_relative_to_the_reference_position(self):
        assert evaluate_baseline(self.X, 10.0, "Linear", 5.0, 0.5).tolist() == [4.0, 5.0, 6.0]
        assert evaluate_baseline(self.X, 10.0, "Polynomial degree 2", 5.0, 0.5, 0.25).tolist() == [5.0, 5.0, 7.0]

    def test_the_parameter_names(self):
        assert baseline_parameter_names("None") == []
        assert baseline_parameter_names("Constant") == ["baseline"]
        assert baseline_parameter_names("Linear") == ["baseline", "baseline_slope"]
        assert baseline_parameter_names("Polynomial degree 2") == ["baseline", "baseline_slope", "baseline_curvature"]

    def test_an_unknown_baseline(self):
        with pytest.raises(ValueError):
            evaluate_baseline(self.X, 10.0, "Cubic")
        with pytest.raises(ValueError):
            baseline_parameter_names("Cubic")


def pseudo_voigt_parameters(**overrides):
    values = {"amplitude": 4.0, "center": 3.0, "gaussian_width": 4.0, "lorentzian_width": 6.0, "mixing_parameter": 0.5, "baseline": 1.0}
    values.update(overrides)
    return values


def reference_fwhm(parameters):
    half = parameters["baseline"] + parameters["amplitude"] / 2.0

    def excess(x):
        return pseudo_voigt(x, parameters["amplitude"], parameters["center"], parameters["gaussian_width"],
                            parameters["lorentzian_width"], parameters["mixing_parameter"], parameters["baseline"]) - half

    reach = 10.0 * max(parameters["gaussian_width"], parameters["lorentzian_width"])
    return 2.0 * (brentq(excess, parameters["center"], parameters["center"] + reach) - parameters["center"])


class TestFwhm:
    @pytest.mark.parametrize("model", ["Lorentzian", "Gaussian"])
    def test_single_width_models_return_their_width(self, model):
        assert calculate_fwhm({"fwhm": 3.5}, model) == 3.5

    @pytest.mark.parametrize("width", [0.0, -1.0])
    def test_the_width_must_be_positive(self, width):
        with pytest.raises(ValueError, match="FWHM must be positive"):
            calculate_fwhm({"fwhm": width}, "Gaussian")

    def test_unknown_models(self):
        with pytest.raises(ValueError, match="Unknown fitting model"):
            calculate_fwhm({"fwhm": 1.0}, "Voigt")

    @pytest.mark.parametrize("mixing", [0.0, 0.25, 0.5, 1.0])
    def test_pseudo_voigt_matches_a_root_finding_reference(self, mixing):
        parameters = pseudo_voigt_parameters(mixing_parameter=mixing)

        assert calculate_fwhm(parameters, "Pseudo-Voigt") == pytest.approx(reference_fwhm(parameters), rel=2e-3)

    def test_the_pure_limits_return_the_matching_width(self):
        assert calculate_fwhm(pseudo_voigt_parameters(mixing_parameter=0.0), "Pseudo-Voigt") == pytest.approx(4.0, rel=2e-3)
        assert calculate_fwhm(pseudo_voigt_parameters(mixing_parameter=1.0), "Pseudo-Voigt") == pytest.approx(6.0, rel=2e-3)

    def test_the_baseline_and_position_do_not_change_the_width(self):
        plain = calculate_fwhm(pseudo_voigt_parameters(), "Pseudo-Voigt")

        moved = calculate_fwhm(pseudo_voigt_parameters(baseline=-50.0, center=1000.0), "Pseudo-Voigt")

        assert moved == pytest.approx(plain, rel=1e-6)

    @pytest.mark.parametrize("field, message", [
        ("amplitude", "amplitude must be positive"), ("gaussian_width", "Gaussian width must be positive"),
        ("lorentzian_width", "Lorentzian width must be positive")])
    @pytest.mark.parametrize("value", [0.0, -1.0])
    def test_pseudo_voigt_inputs_must_be_positive(self, field, message, value):
        with pytest.raises(ValueError, match=message):
            calculate_fwhm(pseudo_voigt_parameters(**{field: value}), "Pseudo-Voigt")


class TestPeakArea:
    def test_lorentzian_and_gaussian(self):
        assert calculate_peak_area({"amplitude": 3.0, "fwhm": 4.0}, "Lorentzian") == pytest.approx(np.pi * 3.0 * 4.0 / 2.0)
        assert calculate_peak_area({"amplitude": 3.0, "fwhm": 4.0}, "Gaussian") == pytest.approx(
            3.0 * 4.0 * np.sqrt(np.pi / (4.0 * np.log(2.0))))

    @pytest.mark.parametrize("model", ["Lorentzian", "Gaussian"])
    def test_it_agrees_with_the_current_area_function(self, model):
        assert calculate_peak_area({"amplitude": 3.0, "fwhm": 4.0}, model) == pytest.approx(peak_area(model, 3.0, 4.0))

    def test_gaussian_area_matches_numerical_integration(self):
        x = np.linspace(-40.0, 40.0, 40001)
        curve = gaussian(x, 3.0, 0.0, 4.0, 0.0)

        assert calculate_peak_area({"amplitude": 3.0, "fwhm": 4.0}, "Gaussian") == pytest.approx(
            float(np.sum((curve[1:] + curve[:-1]) * np.diff(x)) / 2.0), rel=1e-6)

    def test_pseudo_voigt_blends_the_two_areas(self):
        parameters = {"amplitude": 3.0, "gaussian_width": 4.0, "lorentzian_width": 6.0, "mixing_parameter": 0.25}
        lorentz = np.pi * 3.0 * 6.0 / 2.0
        gauss = 3.0 * 4.0 * np.sqrt(np.pi / (4.0 * np.log(2.0)))

        assert calculate_peak_area(parameters, "Pseudo-Voigt") == pytest.approx(0.25 * lorentz + 0.75 * gauss)
        assert calculate_peak_area({**parameters, "mixing_parameter": 7.0}, "Pseudo-Voigt") == pytest.approx(lorentz)
        assert calculate_peak_area({**parameters, "mixing_parameter": -7.0}, "Pseudo-Voigt") == pytest.approx(gauss)

    def test_unknown_models(self):
        with pytest.raises(ValueError, match="Unknown fitting model"):
            calculate_peak_area({"amplitude": 1.0, "fwhm": 1.0}, "Voigt")
