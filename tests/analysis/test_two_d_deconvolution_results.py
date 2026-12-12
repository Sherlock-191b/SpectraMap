# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Per-pixel result storage, component pruning, representative bounds and detection direction."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis.two_d_deconvolution import (
    DeconvolutionComponent as Component,
    DeconvolutionResultMap,
    _bayesian_information,
    _component_area,
    _detection_direction,
    _free_parameter_count,
    _write_pixel_result,
    apply_representative_bounds,
    fit_representative_spectrum,
    prune_insignificant_components,
)

X = np.linspace(0.0, 100.0, 401)


def gaussian(centre, height, width):
    return height * np.exp(-4.0 * np.log(2.0) * ((X - centre) / width) ** 2)


def new_maps(count=2, shape=(2, 3), points=9):
    shared = np.full(shape + (points,), np.nan, dtype=np.float32)
    return [DeconvolutionResultMap(shape, points, shared) for _ in range(count)]


def fake_fit(components, x=None, errors=None, baseline=None, residual=None, r_squared=0.97):
    x = np.linspace(10.0, 90.0, 9) if x is None else np.asarray(x, dtype=float)
    baseline = np.full(x.size, 2.0) if baseline is None else np.asarray(baseline, dtype=float)
    return SimpleNamespace(
        x=x, baseline=baseline, total_fit=baseline + 1.0,
        residual=np.array([0.3, -0.4, 0.0, 0.5] * 3)[: x.size] if residual is None else residual,
        r_squared=r_squared, components=components, component_errors=errors)


class TestWritePixelResult:
    def components(self):
        return [Component("A", "Gaussian", 40.0, 6.0, 10.0), Component("B", "Pseudo-Voigt", 60.0, 8.0, -4.0, mixing=0.3)]

    def test_every_component_goes_to_its_own_map(self):
        components, maps = self.components(), new_maps()
        fit = fake_fit(components, errors=[
            {"center": 0.1, "fwhm": 0.2, "amplitude": 0.3, "area": 0.4, "mixing": 0.5},
            {"center": 1.1, "fwhm": 1.2, "amplitude": 1.3, "area": 1.4, "mixing": 0.05}])

        _write_pixel_result(maps, fit, components, 1, 2, np.linspace(10.0, 90.0, 9), "deconvolution")

        first, second = maps
        assert (first.peak_position[1, 2], first.peak_amplitude[1, 2], first.fwhm[1, 2]) == (40.0, 10.0, 6.0)
        assert (second.peak_position[1, 2], second.peak_amplitude[1, 2], second.fwhm[1, 2]) == (60.0, -4.0, 8.0)
        assert first.peak_area[1, 2] == pytest.approx(_component_area(components[0], 40.0, 6.0, 10.0, 0.5))
        assert second.peak_area[1, 2] == pytest.approx(_component_area(components[1], 60.0, 8.0, -4.0, 0.3))
        assert first.peak_intensity[1, 2] == pytest.approx(12.0) and second.peak_intensity[1, 2] == pytest.approx(-2.0)
        assert first.baseline[1, 2] == pytest.approx(2.0)
        assert (first.detected_peak_position[1, 2], first.initial_fwhm[1, 2]) == (40.0, 6.0)
        assert (first.fit_minimum[1, 2], first.fit_maximum[1, 2]) == (10.0, 90.0)
        assert first.fit_status[1, 2] == "valid" and first.error_message[1, 2] == "" and first.fit_source[1, 2] == "deconvolution"
        assert first.r_squared[1, 2] == 0.97 and np.isnan(first.peak_position[0, 0])

    def test_the_residual_is_stored_as_a_rms_value(self):
        components, maps = self.components(), new_maps()
        fit = fake_fit(components)

        _write_pixel_result(maps, fit, components, 0, 0, np.linspace(10.0, 90.0, 9), "x")

        assert maps[0].fit_residual[0, 0] == pytest.approx(np.sqrt(np.mean(fit.residual ** 2)))

    def test_polarity_and_mixing(self):
        components, maps = self.components(), new_maps()

        _write_pixel_result(maps, fake_fit(components), components, 0, 0, np.linspace(10.0, 90.0, 9), "x")

        assert (maps[0].peak_polarity[0, 0], maps[1].peak_polarity[0, 0]) == (1.0, -1.0)
        assert np.isnan(maps[0].mixing[0, 0]) and maps[1].mixing[0, 0] == 0.3

    def test_uncertainties_are_mapped_and_the_mixing_error_is_pseudo_voigt_only(self):
        components, maps = self.components(), new_maps()
        errors = [{"center": 0.1, "fwhm": 0.2, "amplitude": 0.3, "area": 0.4, "mixing": 0.5},
                  {"center": 1.1, "fwhm": 1.2, "amplitude": 1.3, "area": None, "mixing": 0.05}]

        _write_pixel_result(maps, fake_fit(components, errors=errors), components, 0, 0, np.linspace(10.0, 90.0, 9), "x")

        first, second = maps
        assert (first.peak_position_error[0, 0], first.fwhm_error[0, 0], first.peak_amplitude_error[0, 0],
                first.peak_area_error[0, 0]) == (0.1, 0.2, 0.3, 0.4)
        assert np.isnan(first.mixing_error[0, 0]) and second.mixing_error[0, 0] == 0.05
        assert np.isnan(second.peak_area_error[0, 0]) and second.peak_position_error[0, 0] == 1.1

    def test_no_uncertainties_gives_nan(self):
        components, maps = self.components(), new_maps()

        _write_pixel_result(maps, fake_fit(components, errors=None), components, 0, 0, np.linspace(10.0, 90.0, 9), "x")

        assert np.isnan(maps[0].peak_position_error[0, 0])

    def test_the_total_curve_is_placed_on_the_pixels_own_axis(self):
        components, maps = self.components(), new_maps(shape=(1, 1), points=11)
        x_values = np.linspace(0.0, 100.0, 11)
        fit = fake_fit(components, x=x_values[2:9], baseline=np.full(7, 2.0))

        _write_pixel_result(maps, fit, components, 0, 0, x_values, "x")

        curve = maps[0].total_fitted_curves[0, 0]
        assert np.isnan(curve[:2]).all() and np.isnan(curve[9:]).all()
        assert curve[2:9] == pytest.approx(3.0) and maps[1].total_fitted_curves is maps[0].total_fitted_curves

    def test_a_descending_axis_gets_the_curve_in_the_right_order(self):
        components, maps = self.components(), new_maps(shape=(1, 1), points=11)
        x_values = np.linspace(100.0, 0.0, 11)
        total = np.arange(11.0)
        fit = fake_fit(components, x=np.sort(x_values), baseline=np.zeros(11))
        fit.total_fit = total

        _write_pixel_result(maps, fit, components, 0, 0, x_values, "x")

        assert maps[0].total_fitted_curves[0, 0][::-1] == pytest.approx(total)

    def test_a_curve_that_does_not_fit_the_axis_is_left_empty(self):
        components, maps = self.components(), new_maps(shape=(1, 1), points=11)
        fit = fake_fit(components, x=np.linspace(0.0, 100.0, 5), baseline=np.zeros(5))

        _write_pixel_result(maps, fit, components, 0, 0, np.linspace(0.0, 100.0, 11), "x")

        assert np.isnan(maps[0].total_fitted_curves[0, 0]).all()

    def test_maps_without_total_curve_storage_are_fine(self):
        components = self.components()
        maps = [DeconvolutionResultMap((1, 1), 11), DeconvolutionResultMap((1, 1), 11)]

        _write_pixel_result(maps, fake_fit(components), components, 0, 0, np.linspace(10.0, 90.0, 9), "x")

        assert maps[0].fit_status[0, 0] == "valid"

    def test_baseline_slope_and_curvature_come_from_a_quadratic_fit_of_the_baseline(self):
        components, maps = self.components(), new_maps()
        x = np.linspace(10.0, 90.0, 9)

        _write_pixel_result(maps, fake_fit(components, x=x, baseline=1.0 + 0.5 * x + 0.01 * x ** 2), components, 0, 0, x, "x")

        assert maps[0].baseline_curvature[0, 0] == pytest.approx(0.01) and maps[0].baseline_slope[0, 0] == pytest.approx(0.5)

    def test_short_fits_use_a_line_or_nothing(self):
        components = self.components()
        two, one = new_maps(shape=(1, 1), points=401), new_maps(shape=(1, 1), points=401)
        x_values = np.linspace(0.0, 100.0, 401)

        _write_pixel_result(two, fake_fit(components, x=[10.0, 20.0], baseline=[1.0, 3.0]), components, 0, 0, x_values, "x")
        _write_pixel_result(one, fake_fit(components, x=[10.0], baseline=[1.0]), components, 0, 0, x_values, "x")

        assert two[0].baseline_slope[0, 0] == pytest.approx(0.2) and two[0].baseline_curvature[0, 0] == 0.0
        assert one[0].baseline_slope[0, 0] == 0.0 and one[0].baseline_curvature[0, 0] == 0.0

    def test_surviving_components_are_written_to_their_original_maps(self):
        components, maps = self.components(), new_maps(count=3)
        survivors = [components[0], components[1]]

        _write_pixel_result(maps, fake_fit(survivors), survivors, 0, 0, np.linspace(10.0, 90.0, 9), "x", component_indices=[0, 2])

        assert maps[0].peak_position[0, 0] == 40.0 and maps[2].peak_position[0, 0] == 60.0
        assert np.isnan(maps[1].peak_position[0, 0])

    def test_more_components_than_maps_stop_at_the_last_map(self):
        components = self.components()

        _write_pixel_result(new_maps(count=1), fake_fit(components), components, 0, 0, np.linspace(10.0, 90.0, 9), "x")

    def test_the_callers_components_are_used_when_the_fit_carries_none(self):
        components, maps = self.components(), new_maps()

        _write_pixel_result(maps, fake_fit([]), components, 0, 0, np.linspace(10.0, 90.0, 9), "x")

        assert maps[1].peak_position[0, 0] == 60.0

    def test_dropped_components_are_blanked_and_explained(self):
        components, maps = self.components(), new_maps(count=3)
        for result_map in maps:
            result_map.peak_position[0, 0] = 5.0
            result_map.baseline_curvature[0, 0] = 9.0
            result_map.mixing[0, 0] = 0.4
            result_map.fit_status[0, 0] = "valid"

        _write_pixel_result(maps, fake_fit(components), components, 0, 0, np.linspace(10.0, 90.0, 9), "deconvolution",
                            component_indices=[0, 1], dropped_components={2: 3.14159, 7: 1.0})

        dropped = maps[2]
        assert np.isnan(dropped.peak_position[0, 0]) and np.isnan(dropped.mixing[0, 0])
        assert dropped.baseline_curvature[0, 0] == 0.0 and dropped.fit_status[0, 0] == "no_peak"
        assert dropped.error_message[0, 0] == "This component is not statistically significant in this pixel (BIC improvement 3.1)."
        assert dropped.fit_source[0, 0] == "deconvolution" and maps[0].fit_status[0, 0] == "valid"


class TestInformationCriterion:
    def test_free_parameters_are_counted_from_the_layout(self):
        components = [Component(model="Gaussian"), Component(model="Pseudo-Voigt"), Component(model="Gaussian", fixed_center=True)]

        assert _free_parameter_count(components, "Constant") == 3 + 4 + 2 + 1
        assert _free_parameter_count(components, "None") == 9
        assert _free_parameter_count(components, "Polynomial degree 2") == 12

    def test_the_formula(self):
        residual = np.array([1.0, -2.0, 2.0, 0.0])

        assert _bayesian_information(residual, 4, 3) == pytest.approx(4 * np.log(9.0 / 4.0) + 3 * np.log(4.0))

    def test_a_perfect_fit_does_not_break_the_logarithm(self):
        assert np.isfinite(_bayesian_information(np.zeros(10), 10, 3))

    def test_more_parameters_are_penalised(self):
        residual = np.array([1.0, -1.0, 0.5, -0.5])

        assert _bayesian_information(residual, 4, 5) > _bayesian_information(residual, 4, 2)


class TestPruning:
    def data(self, rng, *peaks):
        y = 2.0 + rng.normal(0.0, 0.05, X.size)
        for centre, height, width in peaks:
            y = y + gaussian(centre, height, width)
        return y

    def fitter(self, y):
        return lambda components: fit_representative_spectrum(X, y, components)

    def test_a_component_that_fits_only_noise_is_dropped(self, rng):
        y = self.data(rng, (40.0, 10.0, 6.0))
        fit_function = self.fitter(y)
        components = [Component("A", "Gaussian", 40.0, 6.0, 10.0),
                      Component("B", "Gaussian", 75.0, 6.0, 0.5, lower_center=70.0, upper_center=80.0)]

        final, kept, dropped = prune_insignificant_components(fit_function(components), fit_function, "Constant")

        assert kept == [0] and list(dropped) == [1] and dropped[1] < 10.0
        assert len(final.components) == 1 and final.components[0].center == pytest.approx(40.0, abs=0.05)

    def test_two_real_peaks_are_both_kept(self, rng):
        y = self.data(rng, (40.0, 10.0, 6.0), (60.0, 6.0, 8.0))
        fit_function = self.fitter(y)
        components = [Component("A", "Gaussian", 40.0, 6.0, 10.0), Component("B", "Gaussian", 60.0, 8.0, 6.0)]
        fit = fit_function(components)

        final, kept, dropped = prune_insignificant_components(fit, fit_function, "Constant")

        assert kept == [0, 1] and dropped == {} and final is fit

    def test_the_original_index_is_reported_after_earlier_drops(self, rng):
        y = self.data(rng, (40.0, 10.0, 6.0), (60.0, 6.0, 8.0))
        fit_function = self.fitter(y)
        components = [Component("A", "Gaussian", 40.0, 6.0, 10.0),
                      Component("M", "Gaussian", 20.0, 6.0, 0.5, lower_center=10.0, upper_center=30.0),
                      Component("B", "Gaussian", 60.0, 8.0, 6.0)]

        final, kept, dropped = prune_insignificant_components(fit_function(components), fit_function, "Constant")

        assert kept == [0, 2] and list(dropped) == [1]
        assert [c.name for c in final.components] == ["A", "B"]

    def test_a_high_threshold_removes_the_weakest_until_one_is_left(self, rng):
        y = self.data(rng, (40.0, 10.0, 6.0), (60.0, 6.0, 8.0))
        fit_function = self.fitter(y)
        components = [Component("A", "Gaussian", 40.0, 6.0, 10.0), Component("B", "Gaussian", 60.0, 8.0, 6.0)]

        final, kept, dropped = prune_insignificant_components(fit_function(components), fit_function, "Constant", 1e9)

        assert kept == [0] and list(dropped) == [1] and len(final.components) == 1

    def test_a_single_component_is_never_removed(self, rng):
        y = self.data(rng, (40.0, 10.0, 6.0))
        fit_function = self.fitter(y)
        fit = fit_function([Component("A", "Gaussian", 40.0, 6.0, 10.0)])

        final, kept, dropped = prune_insignificant_components(fit, fit_function, "Constant", 1e9)

        assert kept == [0] and dropped == {} and final is fit

    def test_components_with_a_fixed_amplitude_are_never_candidates(self, rng):
        y = self.data(rng, (40.0, 10.0, 6.0))
        fit_function = self.fitter(y)
        components = [Component("A", "Gaussian", 40.0, 6.0, 10.0, fixed_amplitude=True),
                      Component("B", "Gaussian", 75.0, 6.0, 0.0, fixed_amplitude=True)]

        final, kept, dropped = prune_insignificant_components(fit_function(components), fit_function, "Constant", 1e9)

        assert kept == [0, 1] and dropped == {}

    def test_refits_that_fail_are_skipped(self, rng):
        y = self.data(rng, (40.0, 10.0, 6.0))
        components = [Component("A", "Gaussian", 40.0, 6.0, 10.0), Component("B", "Gaussian", 75.0, 6.0, 0.5)]
        fit = self.fitter(y)(components)

        def failing(_):
            raise ValueError("no")

        final, kept, dropped = prune_insignificant_components(fit, failing, "Constant")

        assert kept == [0, 1] and dropped == {} and final is fit


class TestRepresentativeBounds:
    def test_the_default_windows(self):
        component = Component("A", "Gaussian", 50.0, 6.0, 10.0)

        bounded = apply_representative_bounds([component])[0]

        assert (bounded.lower_center, bounded.upper_center) == (44.0, 56.0)
        assert (bounded.lower_fwhm, bounded.upper_fwhm) == (1.5, 24.0)
        assert (bounded.lower_amplitude, bounded.upper_amplitude) == (0.0, None)

    def test_a_dip_keeps_its_sign(self):
        bounded = apply_representative_bounds([Component(amplitude=-5.0)])[0]

        assert (bounded.lower_amplitude, bounded.upper_amplitude) == (None, 0.0)

    def test_a_zero_amplitude_is_left_unbounded(self):
        bounded = apply_representative_bounds([Component(amplitude=0.0, lower_amplitude=-2.0)])[0]

        assert (bounded.lower_amplitude, bounded.upper_amplitude) == (-2.0, None)

    def test_the_window_sizes_are_adjustable(self):
        bounded = apply_representative_bounds([Component(center=50.0, fwhm=6.0)], center_window_fwhm=2.0, fwhm_range_factor=2.0)[0]

        assert (bounded.lower_center, bounded.upper_center) == (38.0, 62.0)
        assert (bounded.lower_fwhm, bounded.upper_fwhm) == (3.0, 12.0)

    def test_the_users_own_bounds_are_never_exceeded(self):
        component = Component(center=50.0, fwhm=6.0, amplitude=10.0, lower_center=47.0, upper_center=70.0,
                              lower_fwhm=0.5, upper_fwhm=10.0, lower_amplitude=-5.0, upper_amplitude=50.0)

        bounded = apply_representative_bounds([component])[0]

        assert (bounded.lower_center, bounded.upper_center) == (47.0, 56.0)
        assert (bounded.lower_fwhm, bounded.upper_fwhm) == (1.5, 10.0)
        assert (bounded.lower_amplitude, bounded.upper_amplitude) == (0.0, 50.0)

    def test_a_negative_amplitude_with_a_user_lower_bound(self):
        bounded = apply_representative_bounds([Component(amplitude=-5.0, lower_amplitude=-20.0)])[0]

        assert (bounded.lower_amplitude, bounded.upper_amplitude) == (-20.0, 0.0)

    def test_conflicting_bounds_are_left_as_the_user_set_them(self):
        component = Component(center=50.0, fwhm=6.0, lower_center=70.0, upper_center=80.0)

        bounded = apply_representative_bounds([component])[0]

        assert (bounded.lower_center, bounded.upper_center) == (70.0, 80.0)

    def test_fixed_parameters_get_no_bounds(self):
        component = Component(center=50.0, fwhm=6.0, amplitude=10.0, fixed_center=True, fixed_fwhm=True, fixed_amplitude=True)

        bounded = apply_representative_bounds([component])[0]

        assert bounded == component

    def test_copies_are_returned(self):
        component = Component(center=50.0, fwhm=6.0)

        bounded = apply_representative_bounds([component])

        assert bounded[0] is not component and component.lower_center is None


class TestDetectionDirection:
    def test_an_explicit_setting_wins(self):
        assert _detection_direction([Component(amplitude=5.0)], {"peak_direction": "Negative only"}) == "Negative only"

    @pytest.mark.parametrize("amplitudes, expected", [
        ([5.0, 3.0], "Positive only"),
        ([-5.0, -3.0], "Negative only"),
        ([5.0, -3.0], "Positive and negative"),
        ([0.0, 0.0], "Positive only"),
        ([0.0, -2.0], "Negative only"),
        ([], "Positive only"),
    ])
    def test_the_direction_follows_the_signs_of_the_amplitudes(self, amplitudes, expected):
        components = [Component(amplitude=value) for value in amplitudes]

        assert _detection_direction(components, {}) == expected
