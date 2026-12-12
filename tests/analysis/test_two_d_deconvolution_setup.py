# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Deconvolution model set-up, screening, uncertainties and component labelling."""

import numpy as np
import pytest

from spectramap.analysis.fitting_models import DEFAULT_MIXING, peak_area_error
from spectramap.analysis.two_d_deconvolution import (
    DeconvolutionComponent as Component,
    _align_component_results,
    _baseline_values,
    _build_parameter_layout,
    _component_curve,
    _component_errors,
    _fits_slot,
    _model_function,
    _prepare_spectrum,
    _unpack_parameters,
    screen_pixel_for_deconvolution,
)


class TestParameterLayout:
    def test_free_parameters_are_listed_per_component_then_the_baseline(self):
        components = [Component(center=10.0, fwhm=2.0, amplitude=5.0), Component(center=20.0, fwhm=3.0, amplitude=7.0)]

        names, initial, (lower, upper) = _build_parameter_layout(components, "Constant")

        assert names == ["c0_center", "c0_fwhm", "c0_amplitude", "c1_center", "c1_fwhm", "c1_amplitude", "baseline_offset"]
        assert initial.tolist() == [10.0, 2.0, 5.0, 20.0, 3.0, 7.0, 0.0]
        assert np.isneginf(lower[[0, 2, 6]]).all() and lower[1] == 1e-12
        assert np.isposinf(upper).all()

    def test_user_bounds_are_used(self):
        component = Component(
            center=10.0, lower_center=8.0, upper_center=12.0, lower_fwhm=1.0, upper_fwhm=4.0,
            lower_amplitude=0.0, upper_amplitude=100.0)

        _, _, (lower, upper) = _build_parameter_layout([component], "None")

        assert lower.tolist() == [8.0, 1.0, 0.0] and upper.tolist() == [12.0, 4.0, 100.0]

    def test_fixed_parameters_are_left_out(self):
        component = Component(fixed_center=True, fixed_amplitude=True)

        names, initial, bounds = _build_parameter_layout([component], "None")

        assert names == ["c0_fwhm"] and initial.shape == bounds[0].shape == bounds[1].shape == (1,)

    def test_a_zero_width_start_is_raised_to_a_tiny_positive_number(self):
        _, initial, _ = _build_parameter_layout([Component(fwhm=0.0)], "None")

        assert initial[1] == 1e-12

    def test_pseudo_voigt_adds_a_mixing_parameter_limited_to_zero_one(self):
        free = Component(model="Pseudo-Voigt", mixing=0.3, lower_mixing=-1.0, upper_mixing=2.0)
        fixed = Component(model="Pseudo-Voigt", fixed_mixing=True)
        tight = Component(model="Pseudo-Voigt", mixing=0.5, lower_mixing=0.2, upper_mixing=0.8)

        names, initial, (lower, upper) = _build_parameter_layout([free, fixed, tight], "None")

        assert names.count("c0_mixing") == 1 and "c1_mixing" not in names and "c2_mixing" in names
        assert (initial[3], lower[3], upper[3]) == (0.3, 0.0, 1.0)
        assert (lower[-1], upper[-1]) == (0.2, 0.8)

    def test_the_start_mixing_is_clipped(self):
        _, initial, _ = _build_parameter_layout([Component(model="Pseudo-Voigt", mixing=3.0)], "None")

        assert initial[3] == 1.0

    @pytest.mark.parametrize("mode, extra", [
        ("None", []),
        ("Constant", ["baseline_offset"]),
        ("Linear", ["baseline_offset", "baseline_slope"]),
        ("Quadratic", ["baseline_offset", "baseline_slope", "baseline_curvature"]),
        ("Polynomial degree 2", ["baseline_offset", "baseline_slope", "baseline_curvature"]),
    ])
    def test_baseline_parameters(self, mode, extra):
        names, initial, (lower, upper) = _build_parameter_layout([Component()], mode)

        assert names[3:] == extra
        assert initial[3:].tolist() == [0.0] * len(extra)
        assert np.isneginf(lower[3:]).all() and np.isposinf(upper[3:]).all()

    def test_an_unknown_baseline(self):
        with pytest.raises(ValueError, match="Unknown baseline"):
            _build_parameter_layout([Component()], "Cubic")


class TestUnpackingAndModel:
    def test_values_come_from_the_fit_or_from_the_fixed_settings(self):
        components = [Component(center=10.0, fwhm=2.0, amplitude=5.0, fixed_fwhm=True),
                      Component(model="Pseudo-Voigt", center=20.0, mixing=0.4, fixed_mixing=True)]
        names, _, _ = _build_parameter_layout(components, "Linear")
        values = dict(zip(names, np.arange(1.0, 100.0)))

        unpacked, offset, slope, curvature = _unpack_parameters([values[n] for n in names], names, components)

        assert unpacked[0] == (values["c0_center"], 2.0, values["c0_amplitude"], DEFAULT_MIXING)
        assert unpacked[1] == (values["c1_center"], values["c1_fwhm"], values["c1_amplitude"], 0.4)
        assert (offset, slope, curvature) == (values["baseline_offset"], values["baseline_slope"], 0.0)

    def test_a_fitted_mixing_is_used(self):
        component = Component(model="Pseudo-Voigt", mixing=0.4)
        names, _, _ = _build_parameter_layout([component], "None")

        unpacked, *_ = _unpack_parameters([1.0, 2.0, 3.0, 0.9], names, [component])

        assert unpacked[0][3] == 0.9

    def test_fixed_values_are_used_even_when_no_parameter_exists_for_them(self):
        component = Component(center=10.0, fwhm=2.0, amplitude=5.0, fixed_center=True, fixed_fwhm=True, fixed_amplitude=True)

        assert _unpack_parameters([], [], [component])[0] == [(10.0, 2.0, 5.0, DEFAULT_MIXING)]

    X = np.linspace(0.0, 10.0, 11)

    def test_baseline_shapes(self):
        x = self.X

        assert _baseline_values(x, 2.0, 1.0, 0.5, 5.0, "None").tolist() == [0.0] * 11
        assert _baseline_values(x, 2.0, 1.0, 0.5, 5.0, "Constant").tolist() == [2.0] * 11
        assert _baseline_values(x, 2.0, 1.0, 0.5, 5.0, "Linear") == pytest.approx(2.0 + (x - 5.0))
        assert _baseline_values(x, 2.0, 1.0, 0.5, 5.0, "Polynomial degree 2") == pytest.approx(
            2.0 + (x - 5.0) + 0.5 * (x - 5.0) ** 2)

    def test_the_baseline_offset_is_the_value_at_the_reference_point(self):
        assert _baseline_values(np.array([5.0]), 2.0, 3.0, 0.0, 5.0, "Linear")[0] == 2.0

    def test_the_model_is_the_baseline_plus_every_component(self):
        components = [Component(model="Gaussian", center=3.0, fwhm=2.0, amplitude=4.0),
                      Component(model="Lorentzian", center=7.0, fwhm=1.5, amplitude=2.0)]
        names, initial, _ = _build_parameter_layout(components, "Linear")
        parameters = initial.copy()
        parameters[-2:] = [1.0, 0.1]
        x = self.X

        total = _model_function(x, *parameters, names=names, components=components, x_reference=5.0, baseline_mode="Linear")

        expected = 1.0 + 0.1 * (x - 5.0)
        expected = expected + _component_curve(x, components[0], 3.0, 2.0, 4.0, 0.5)
        expected = expected + _component_curve(x, components[1], 7.0, 1.5, 2.0, 0.5)
        assert total == pytest.approx(expected)

    def test_with_everything_fixed_the_model_is_the_component_sum(self):
        component = Component(model="Gaussian", center=5.0, fwhm=2.0, amplitude=3.0,
                              fixed_center=True, fixed_fwhm=True, fixed_amplitude=True)

        total = _model_function(self.X, names=[], components=[component], x_reference=5.0, baseline_mode="None")

        assert total.max() == pytest.approx(3.0) and total[5] == pytest.approx(3.0)


class TestPrepareSpectrum:
    def test_sorted_and_finite(self):
        x, y = _prepare_spectrum([3, 1, np.nan, 2, 5, 4, 6], [30, 10, 99, 20, 50, np.inf, 60])

        assert x.tolist() == [1, 2, 3, 5, 6] and y.tolist() == [10, 20, 30, 50, 60]

    def test_unequal_lengths(self):
        with pytest.raises(ValueError, match="equal length"):
            _prepare_spectrum([1, 2, 3, 4, 5], [1, 2, 3])

    def test_at_least_five_finite_points(self):
        with pytest.raises(ValueError, match="five finite points"):
            _prepare_spectrum([1, 2, 3, 4, np.nan], [1, 2, 3, 4, 5])


class TestScreening:
    X = np.linspace(0.0, 100.0, 201)

    def peak(self, centre=50.0, height=20.0, noise=0.5, seed=3, offset=0.0):
        y = height * np.exp(-4 * np.log(2) * ((self.X - centre) / 6.0) ** 2) + offset
        return y + np.random.default_rng(seed).normal(0.0, noise, self.X.size)

    def test_a_clear_peak_at_a_component_passes(self):
        assert screen_pixel_for_deconvolution(self.X, self.peak(), [Component(center=50.0, fwhm=6.0)]) == (True, "")

    def test_any_matching_component_is_enough(self):
        components = [Component(center=10.0, fwhm=4.0), Component(center=50.0, fwhm=6.0)]

        assert screen_pixel_for_deconvolution(self.X, self.peak(noise=0.0), components)[0] is True

    def test_a_flat_pixel_has_no_structure(self):
        assert screen_pixel_for_deconvolution(self.X, np.full(self.X.size, 3.0), [Component(center=50.0)]) == (
            False, "No significant spectral structure above noise.")

    def test_a_peak_far_from_every_component_is_not_enough(self):
        result = screen_pixel_for_deconvolution(self.X, self.peak(noise=0.0), [Component(center=10.0, fwhm=4.0)])

        assert result == (False, "No component has structure above noise.")

    def test_a_tiny_feature_on_a_huge_offset_is_dismissed(self):
        y = self.peak(height=0.5, noise=0.01, offset=1000.0)

        assert screen_pixel_for_deconvolution(self.X, y, [Component(center=50.0, fwhm=6.0)]) == (
            False, "Signal dynamic range is too small.")

    def test_the_dynamic_range_requirement_can_be_relaxed(self):
        y = self.peak(height=0.5, noise=0.01, offset=1000.0)

        result = screen_pixel_for_deconvolution(
            self.X, y, [Component(center=50.0, fwhm=6.0)], minimum_dynamic_range_ratio=1e-4)

        assert result[0] is True

    def test_the_signal_to_noise_requirement_can_be_raised(self):
        y = self.peak(height=3.0, noise=1.0)
        components = [Component(center=50.0, fwhm=6.0)]

        assert screen_pixel_for_deconvolution(self.X, y, components, minimum_snr=1.5)[0] is True
        assert screen_pixel_for_deconvolution(self.X, y, components, minimum_snr=50.0)[0] is False

    def test_the_fitting_range_restricts_the_test(self):
        y = self.peak(noise=0.0)
        components = [Component(center=50.0, fwhm=6.0)]

        assert screen_pixel_for_deconvolution(self.X, y, components, 0.0, 30.0)[0] is False
        assert screen_pixel_for_deconvolution(self.X, y, components, 80.0, 20.0)[0] is True

    def test_a_range_with_too_few_points(self):
        assert screen_pixel_for_deconvolution(self.X, self.peak(), [Component(center=50.0)], 50.0, 52.0) == (
            False, "Too few finite points in the fitting range.")

    def test_bad_spectra_are_reported_not_raised(self):
        assert screen_pixel_for_deconvolution([1.0, 2.0], [1.0, 2.0], [Component()]) == (
            False, "At least five finite points are required.")
        assert screen_pixel_for_deconvolution(self.X, self.X[:-1], [Component()])[1] == "X and Y arrays must have equal length."

    def test_a_component_outside_the_data_is_skipped(self):
        assert screen_pixel_for_deconvolution(self.X, self.peak(noise=0.0), [Component(center=500.0)])[0] is False

    def test_unsorted_input_is_accepted(self):
        order = np.random.default_rng(0).permutation(self.X.size)
        y = self.peak()

        assert screen_pixel_for_deconvolution(self.X[order], y[order], [Component(center=50.0, fwhm=6.0)])[0] is True


class TestComponentErrors:
    NAMES = ["c0_center", "c0_fwhm", "c0_amplitude", "c1_center", "c1_amplitude", "baseline_offset"]

    def test_errors_are_the_square_roots_of_the_variances(self):
        components = [Component(), Component(fixed_fwhm=True)]
        covariance = np.diag([0.04, 0.09, 0.16, 0.25, 0.36, 1.0])

        result = _component_errors(self.NAMES, covariance, components)

        assert result[0]["center"] == pytest.approx(0.2) and result[0]["fwhm"] == pytest.approx(0.3)
        assert result[0]["amplitude"] == pytest.approx(0.4)
        assert result[1]["center"] == pytest.approx(0.5) and result[1]["amplitude"] == pytest.approx(0.6)
        assert result[1]["fwhm"] is None and result[0]["mixing"] is None and result[0]["area"] is None

    def test_bad_variances_give_no_error(self):
        covariance = np.diag([-1.0, np.nan, 0.16, 0.25, 0.36, 1.0])

        result = _component_errors(self.NAMES, covariance, [Component(), Component()])

        assert result[0]["center"] is None and result[0]["fwhm"] is None and result[0]["amplitude"] == pytest.approx(0.4)

    def test_a_covariance_of_the_wrong_shape_gives_nothing(self):
        result = _component_errors(self.NAMES, np.eye(3), [Component()])

        assert result == [{"center": None, "fwhm": None, "amplitude": None, "mixing": None, "area": None}]

    def test_the_mixing_error_is_reported_for_pseudo_voigt(self):
        names = ["c0_center", "c0_fwhm", "c0_amplitude", "c0_mixing"]

        result = _component_errors(names, np.diag([1.0, 1.0, 1.0, 0.0025]), [Component(model="Pseudo-Voigt")])

        assert result[0]["mixing"] == pytest.approx(0.05)

    @pytest.mark.parametrize("model", ["Gaussian", "Lorentzian", "Pseudo-Voigt"])
    def test_the_area_error_uses_the_amplitude_width_covariance(self, model):
        names = ["c0_center", "c0_fwhm", "c0_amplitude"] + (["c0_mixing"] if model == "Pseudo-Voigt" else [])
        covariance = np.diag([1.0, 0.04, 0.09] + ([0.01] if model == "Pseudo-Voigt" else []))
        covariance[1, 2] = covariance[2, 1] = 0.01
        component = Component(model=model)

        result = _component_errors(names, covariance, [component], [(10.0, -4.0, 3.0, 0.4)])

        keys = [2, 1] + ([3] if model == "Pseudo-Voigt" else [])
        expected = peak_area_error(model, 3.0, 4.0, 0.4, covariance[np.ix_(keys, keys)])
        assert result[0]["area"] == pytest.approx(expected)
        assert result[0]["area"] > 0.0

    def test_fixed_parameters_count_as_exactly_known_in_the_area_error(self):
        names = ["c0_center", "c0_amplitude"]
        component = Component(model="Gaussian", fixed_fwhm=True)

        result = _component_errors(names, np.diag([1.0, 0.09]), [component], [(10.0, 4.0, 3.0, 0.5)])

        expected = peak_area_error("Gaussian", 3.0, 4.0, 0.5, np.array([[0.09, 0.0], [0.0, 0.0]]))
        assert result[0]["area"] == pytest.approx(expected)

    def test_non_finite_covariance_blocks_the_area_error(self):
        names = ["c0_center", "c0_fwhm", "c0_amplitude"]
        covariance = np.diag([1.0, np.nan, 0.09])

        assert _component_errors(names, covariance, [Component()], [(10.0, 4.0, 3.0, 0.5)])[0]["area"] is None


class TestSlotBounds:
    def test_inside_or_unbounded(self):
        assert _fits_slot(Component(), (1.0, 2.0, 3.0))
        assert _fits_slot(Component(lower_center=0.0, upper_center=5.0, lower_fwhm=1.0, upper_fwhm=3.0,
                                    lower_amplitude=0.0, upper_amplitude=10.0), (1.0, 2.0, 3.0))

    @pytest.mark.parametrize("values", [(-1.0, 2.0, 3.0), (6.0, 2.0, 3.0), (1.0, 0.5, 3.0), (1.0, 4.0, 3.0),
                                        (1.0, 2.0, -1.0), (1.0, 2.0, 11.0)])
    def test_outside_a_bound(self, values):
        component = Component(lower_center=0.0, upper_center=5.0, lower_fwhm=1.0, upper_fwhm=3.0,
                              lower_amplitude=0.0, upper_amplitude=10.0)

        assert not _fits_slot(component, values)

    def test_a_tiny_overshoot_is_tolerated(self):
        assert _fits_slot(Component(lower_center=0.0, upper_center=5.0), (5.0 + 1e-10, 1.0, 1.0))


class TestAlignment:
    SWAPPED = [(60.0, 4.0, 5.0, 0.5), (40.0, 4.0, 7.0, 0.5)]
    REFERENCE = [(40.0, 4.0), (60.0, 4.0)]

    def two(self, model="Gaussian", **kwargs):
        return [Component(model=model, center=40.0, fwhm=4.0, **kwargs), Component(model=model, center=60.0, fwhm=4.0, **kwargs)]

    def test_tracking_puts_each_label_on_the_nearest_fitted_component(self):
        aligned, order = _align_component_results(self.two(), self.REFERENCE, self.SWAPPED, "track")

        assert order == [1, 0] and aligned == [self.SWAPPED[1], self.SWAPPED[0]]

    def test_already_aligned_results_are_left_alone(self):
        aligned, order = _align_component_results(self.two(), self.REFERENCE, self.SWAPPED[::-1], "track")

        assert order == [0, 1] and aligned == self.SWAPPED[::-1]

    def test_left_to_right_sorts_by_position(self):
        _, order = _align_component_results(self.two(), self.REFERENCE, self.SWAPPED, "left_to_right")

        assert order == [1, 0]

    def test_tracking_and_sorting_can_disagree(self):
        reference = [(60.0, 4.0), (40.0, 4.0)]
        components = [Component(center=60.0, fwhm=4.0), Component(center=40.0, fwhm=4.0)]
        fitted = [(61.0, 4.0, 5.0, 0.5), (39.0, 4.0, 7.0, 0.5)]

        assert _align_component_results(components, reference, fitted, "track")[1] == [0, 1]
        assert _align_component_results(components, reference, fitted, "left_to_right")[1] == [1, 0]

    def test_width_helps_to_tell_components_apart(self):
        components = [Component(center=50.0, fwhm=2.0), Component(center=50.0, fwhm=10.0)]
        fitted = [(50.0, 10.0, 1.0, 0.5), (50.0, 2.0, 1.0, 0.5)]

        assert _align_component_results(components, [(50.0, 2.0), (50.0, 10.0)], fitted, "track")[1] == [1, 0]

    @pytest.mark.parametrize("labeling", ["off", "anything"])
    def test_off_and_unknown_modes(self, labeling):
        _, order = _align_component_results(self.two(), self.REFERENCE, self.SWAPPED, labeling)

        assert order == ([0, 1] if labeling == "off" else [1, 0])

    def test_a_single_component_is_never_moved(self):
        aligned, order = _align_component_results([Component()], [(0.0, 1.0)], [(5.0, 1.0, 1.0, 0.5)], "track")

        assert order == [0] and aligned == [(5.0, 1.0, 1.0, 0.5)]

    def test_different_models_are_never_swapped(self):
        components = [Component(model="Gaussian", center=40.0), Component(model="Lorentzian", center=60.0)]

        assert _align_component_results(components, self.REFERENCE, self.SWAPPED, "track")[1] == [0, 1]

    @pytest.mark.parametrize("fixed", ["fixed_center", "fixed_fwhm", "fixed_amplitude", "fixed_mixing"])
    def test_components_with_a_fixed_parameter_are_never_moved(self, fixed):
        components = [Component(center=40.0, fwhm=4.0, **{fixed: True}), Component(center=60.0, fwhm=4.0)]

        assert _align_component_results(components, self.REFERENCE, self.SWAPPED, "track")[1] == [0, 1]

    def test_a_swap_that_would_break_a_bound_is_not_applied(self):
        components = [Component(center=40.0, fwhm=4.0, lower_center=50.0, upper_center=100.0),
                      Component(center=60.0, fwhm=4.0, lower_center=0.0, upper_center=50.0)]
        fitted = [(40.0, 4.0, 5.0, 0.5), (60.0, 4.0, 7.0, 0.5)]

        assert _align_component_results(components, self.REFERENCE, fitted, "left_to_right")[1] == [0, 1]

    def test_three_components_are_assigned_optimally(self):
        components = [Component(center=c, fwhm=4.0) for c in (20.0, 50.0, 80.0)]
        reference = [(20.0, 4.0), (50.0, 4.0), (80.0, 4.0)]
        fitted = [(79.0, 4.0, 1.0, 0.5), (21.0, 4.0, 2.0, 0.5), (51.0, 4.0, 3.0, 0.5)]

        aligned, order = _align_component_results(components, reference, fitted, "track")

        assert order == [1, 2, 0] and [item[2] for item in aligned] == [2.0, 3.0, 1.0]

    def test_each_model_group_is_handled_separately(self):
        components = [Component(model="Gaussian", center=20.0, fwhm=4.0), Component(model="Lorentzian", center=40.0, fwhm=4.0),
                      Component(model="Gaussian", center=60.0, fwhm=4.0), Component(model="Lorentzian", center=80.0, fwhm=4.0)]
        reference = [(c.center, 4.0) for c in components]
        fitted = [(60.0, 4.0, 1.0, 0.5), (80.0, 4.0, 2.0, 0.5), (20.0, 4.0, 3.0, 0.5), (40.0, 4.0, 4.0, 0.5)]

        assert _align_component_results(components, reference, fitted, "track")[1] == [2, 3, 0, 1]
