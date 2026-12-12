# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Peak shapes, areas, baselines and name handling used by every fit."""

import numpy as np
import pytest
from scipy.integrate import quad

from spectramap.analysis.fitting_models import (
    DEFAULT_MIXING,
    baseline_parameter_names,
    direction_signs,
    evaluate_baseline,
    height_bounds,
    normalize_baseline_name,
    normalize_peak_direction,
    peak_area,
    peak_area_error,
    peak_profile,
)

SHAPES = ["Gaussian", "Lorentzian", "Pseudo-Voigt"]


class TestNameNormalisation:
    @pytest.mark.parametrize("name, expected", [
        ("none", "None"),
        ("None", "None"),
        (" Constant ", "Constant"),
        ("LINEAR", "Linear"),
        ("Polynomial degree 1", "Linear"),
        ("Quadratic", "Polynomial degree 2"),
        ("polynomial degree 2", "Polynomial degree 2"),
    ])
    def test_baseline_names(self, name, expected):
        assert normalize_baseline_name(name) == expected

    def test_unknown_baseline(self):
        with pytest.raises(ValueError, match="Unknown baseline"):
            normalize_baseline_name("cubic")

    @pytest.mark.parametrize("name, expected", [
        ("Positive only", "Positive only"),
        ("positive", "Positive only"),
        ("POS", "Positive only"),
        ("Negative only", "Negative only"),
        ("neg", "Negative only"),
        ("Positive and negative", "Positive and negative"),
        ("both", "Positive and negative"),
        ("Auto", "Positive and negative"),
    ])
    def test_peak_directions(self, name, expected):
        assert normalize_peak_direction(name) == expected

    def test_unknown_direction(self):
        with pytest.raises(ValueError, match="Unknown peak direction"):
            normalize_peak_direction("sideways")

    @pytest.mark.parametrize("direction, signs", [
        ("Positive only", (1,)),
        ("Negative only", (-1,)),
        ("Positive and negative", (1, -1)),
    ])
    def test_direction_signs(self, direction, signs):
        assert direction_signs(direction) == signs

    @pytest.mark.parametrize("direction, expected", [
        ("Positive only", (0.0, 10.0)),
        ("Negative only", (-10.0, 0.0)),
        ("Positive and negative", (-10.0, 10.0)),
    ])
    def test_height_bounds(self, direction, expected):
        assert height_bounds(direction, 10.0) == expected

    def test_height_limit_sign_is_ignored(self):
        assert height_bounds("Positive and negative", -10.0) == (-10.0, 10.0)


class TestPeakProfile:
    @pytest.mark.parametrize("shape", SHAPES)
    def test_maximum_is_the_height_at_the_centre(self, shape):
        x = np.linspace(40, 60, 2001)

        y = peak_profile(x, shape, 50.0, 7.0, 4.0)

        assert y.max() == pytest.approx(7.0)
        assert x[y.argmax()] == pytest.approx(50.0)

    @pytest.mark.parametrize("shape", ["Gaussian", "Lorentzian"])
    def test_half_height_at_half_the_fwhm(self, shape):
        y = peak_profile([48.0, 52.0], shape, 50.0, 8.0, 4.0)

        assert y == pytest.approx([4.0, 4.0])

    def test_pseudo_voigt_half_height_is_also_at_half_the_fwhm(self):
        y = peak_profile([48.0, 52.0], "Pseudo-Voigt", 50.0, 8.0, 4.0, mixing=0.3)

        assert y == pytest.approx([4.0, 4.0])

    def test_mixing_zero_is_gaussian_and_one_is_lorentzian(self):
        x = np.linspace(40, 60, 101)

        assert peak_profile(x, "Pseudo-Voigt", 50, 3, 4, mixing=0.0) == pytest.approx(
            peak_profile(x, "Gaussian", 50, 3, 4))
        assert peak_profile(x, "Pseudo-Voigt", 50, 3, 4, mixing=1.0) == pytest.approx(
            peak_profile(x, "Lorentzian", 50, 3, 4))

    def test_mixing_is_clipped_to_zero_one(self):
        x = np.linspace(40, 60, 101)

        assert peak_profile(x, "Pseudo-Voigt", 50, 3, 4, mixing=5.0) == pytest.approx(
            peak_profile(x, "Pseudo-Voigt", 50, 3, 4, mixing=1.0))
        assert peak_profile(x, "Pseudo-Voigt", 50, 3, 4, mixing=-2.0) == pytest.approx(
            peak_profile(x, "Pseudo-Voigt", 50, 3, 4, mixing=0.0))

    def test_default_mixing_is_one_half(self):
        x = np.linspace(40, 60, 101)

        assert DEFAULT_MIXING == 0.5
        assert peak_profile(x, "Pseudo-Voigt", 50, 3, 4) == pytest.approx(
            peak_profile(x, "Pseudo-Voigt", 50, 3, 4, mixing=0.5))

    @pytest.mark.parametrize("shape", SHAPES)
    def test_negative_height_gives_a_dip(self, shape):
        y = peak_profile(np.linspace(40, 60, 2001), shape, 50.0, -5.0, 4.0)

        assert y.min() == pytest.approx(-5.0)
        assert y.max() <= 0.0

    @pytest.mark.parametrize("shape", SHAPES)
    def test_profile_is_symmetric(self, shape):
        left, right = peak_profile([47.0, 53.0], shape, 50.0, 1.0, 4.0)

        assert left == pytest.approx(right)

    @pytest.mark.parametrize("shape", SHAPES)
    def test_zero_width_stays_finite(self, shape):
        y = peak_profile([49.0, 50.0, 51.0], shape, 50.0, 1.0, 0.0)

        assert np.all(np.isfinite(y))

    def test_negative_width_is_treated_as_its_absolute_value(self):
        x = np.linspace(40, 60, 101)

        assert peak_profile(x, "Gaussian", 50, 1, -4) == pytest.approx(
            peak_profile(x, "Gaussian", 50, 1, 4))

    def test_accepts_a_list(self):
        assert isinstance(peak_profile([49, 50, 51], "Gaussian", 50, 1, 2), np.ndarray)

    def test_unknown_shape(self):
        with pytest.raises(ValueError, match="Unknown fitting model"):
            peak_profile([1.0], "Cauchy", 0, 1, 1)


class TestPeakArea:
    @pytest.mark.parametrize("shape, mixing", [
        ("Gaussian", 0.5),
        ("Lorentzian", 0.5),
        ("Pseudo-Voigt", 0.0),
        ("Pseudo-Voigt", 0.3),
        ("Pseudo-Voigt", 1.0),
    ])
    def test_analytical_area_matches_numerical_integration(self, shape, mixing):
        numerical, _ = quad(
            lambda t: float(peak_profile(t, shape, 10.0, 3.0, 2.0, mixing)),
            -np.inf, np.inf, limit=500,
        )

        assert peak_area(shape, 3.0, 2.0, mixing) == pytest.approx(numerical, rel=1e-6)

    def test_known_gaussian_and_lorentzian_values(self):
        assert peak_area("Gaussian", 1.0, 1.0) == pytest.approx(np.sqrt(np.pi / (4 * np.log(2))))
        assert peak_area("Lorentzian", 1.0, 1.0) == pytest.approx(np.pi / 2)

    def test_negative_height_gives_negative_area(self):
        assert peak_area("Gaussian", -2.0, 3.0) == pytest.approx(-peak_area("Gaussian", 2.0, 3.0))

    def test_negative_width_is_ignored(self):
        assert peak_area("Lorentzian", 2.0, -3.0) == pytest.approx(peak_area("Lorentzian", 2.0, 3.0))

    def test_area_scales_with_height_and_width(self):
        assert peak_area("Gaussian", 4.0, 6.0) == pytest.approx(4 * peak_area("Gaussian", 1.0, 6.0))
        assert peak_area("Gaussian", 1.0, 6.0) == pytest.approx(6 * peak_area("Gaussian", 1.0, 1.0))

    def test_unknown_shape(self):
        with pytest.raises(ValueError):
            peak_area("Cauchy", 1.0, 1.0)


class TestPeakAreaError:
    @pytest.mark.parametrize("covariance", [
        None,
        [1.0, 2.0],
        np.eye(1),
        np.eye(4),
        np.ones((2, 3)),
        [[np.nan, 0.0], [0.0, 1.0]],
        [[1.0, 0.0], [0.0, np.inf]],
        [[-1.0, 0.0], [0.0, -1.0]],
    ])
    def test_unusable_covariance_gives_none(self, covariance):
        assert peak_area_error("Gaussian", 2.0, 3.0, 0.5, covariance) is None

    @pytest.mark.parametrize("shape", SHAPES)
    def test_matches_numerical_error_propagation_for_height_and_width(self, shape):
        height, fwhm, mixing, step = 2.0, 3.0, 0.3, 1e-6

        d_height = (peak_area(shape, height + step, fwhm, mixing)
                    - peak_area(shape, height - step, fwhm, mixing)) / (2 * step)
        d_width = (peak_area(shape, height, fwhm + step, mixing)
                   - peak_area(shape, height, fwhm - step, mixing)) / (2 * step)

        error = peak_area_error(shape, height, fwhm, mixing, np.eye(2))

        assert error == pytest.approx(np.hypot(d_height, d_width), rel=1e-6)

    def test_free_mixing_term_matches_numerical_derivative(self):
        height, fwhm, mixing, step = 2.0, 3.0, 0.3, 1e-6
        d_height = (peak_area("Pseudo-Voigt", height + step, fwhm, mixing)
                    - peak_area("Pseudo-Voigt", height - step, fwhm, mixing)) / (2 * step)
        d_width = (peak_area("Pseudo-Voigt", height, fwhm + step, mixing)
                   - peak_area("Pseudo-Voigt", height, fwhm - step, mixing)) / (2 * step)
        d_mixing = (peak_area("Pseudo-Voigt", height, fwhm, mixing + step)
                    - peak_area("Pseudo-Voigt", height, fwhm, mixing - step)) / (2 * step)

        error = peak_area_error("Pseudo-Voigt", height, fwhm, mixing, np.eye(3))

        assert error == pytest.approx(np.sqrt(d_height**2 + d_width**2 + d_mixing**2), rel=1e-6)

    @pytest.mark.parametrize("shape", ["Gaussian", "Lorentzian"])
    def test_mixing_does_not_matter_for_pure_shapes(self, shape):
        assert peak_area_error(shape, 2.0, 3.0, 0.5, np.eye(3)) == pytest.approx(
            peak_area_error(shape, 2.0, 3.0, 0.5, np.eye(2)))

    def test_zero_covariance_gives_zero_error(self):
        assert peak_area_error("Gaussian", 2.0, 3.0, 0.5, np.zeros((2, 2))) == 0.0


class TestBaselines:
    X = np.array([0.0, 10.0, 20.0, 30.0])

    def test_none(self):
        assert evaluate_baseline(self.X, 10.0, "None", baseline=5.0).tolist() == [0.0] * 4

    def test_constant(self):
        assert evaluate_baseline(self.X, 10.0, "Constant", baseline=5.0).tolist() == [5.0] * 4

    def test_linear_is_measured_from_the_reference_position(self):
        y = evaluate_baseline(self.X, 10.0, "Linear", baseline=5.0, slope=0.5)

        assert y.tolist() == [0.0, 5.0, 10.0, 15.0]

    def test_quadratic(self):
        y = evaluate_baseline(self.X, 10.0, "Quadratic", baseline=1.0, slope=0.0, curvature=0.01)

        assert y.tolist() == pytest.approx([2.0, 1.0, 2.0, 5.0])

    def test_older_names_work(self):
        a = evaluate_baseline(self.X, 10.0, "Polynomial degree 2", 1.0, 0.1, 0.01)
        b = evaluate_baseline(self.X, 10.0, "Quadratic", 1.0, 0.1, 0.01)

        assert a.tolist() == b.tolist()

    def test_unknown_type(self):
        with pytest.raises(ValueError):
            evaluate_baseline(self.X, 10.0, "cubic")

    @pytest.mark.parametrize("name, expected", [
        ("None", []),
        ("Constant", ["baseline"]),
        ("Linear", ["baseline", "baseline_slope"]),
        ("Quadratic", ["baseline", "baseline_slope", "baseline_curvature"]),
        ("Polynomial degree 1", ["baseline", "baseline_slope"]),
    ])
    def test_parameter_names(self, name, expected):
        assert baseline_parameter_names(name) == expected
