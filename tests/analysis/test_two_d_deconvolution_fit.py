# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Representative-spectrum fit, label repair and pixel seeding helpers of the deconvolution module."""

import numpy as np
import pytest

from spectramap.analysis.two_d_deconvolution import (
    DeconvolutionComponent as Component,
    DeconvolutionResultMap,
    _PER_COMPONENT_FIELDS,
    _scale_amplitudes_to_pixel,
    _seed_components_from_previous,
    fit_representative_spectrum,
    repair_component_labels,
)

X = np.linspace(0.0, 100.0, 401)


def gaussian(centre, height, width):
    return height * np.exp(-4.0 * np.log(2.0) * ((X - centre) / width) ** 2)


def two_peaks(offset=5.0):
    return offset + gaussian(40.0, 10.0, 6.0) + gaussian(60.0, 6.0, 8.0)


def starts(first=38.0, second=62.0, **kwargs):
    return [Component("A", "Gaussian", first, 5.0, 8.0, **kwargs), Component("B", "Gaussian", second, 7.0, 5.0, **kwargs)]


REFERENCE = [Component(center=40.0, fwhm=6.0), Component(center=60.0, fwhm=8.0)]


class TestRepresentativeFit:
    def test_two_overlapping_peaks_and_an_offset_are_recovered(self):
        result = fit_representative_spectrum(X, two_peaks(), starts())

        first, second = result.components
        assert (first.center, first.fwhm, first.amplitude) == pytest.approx((40.0, 6.0, 10.0), abs=1e-3)
        assert (second.center, second.fwhm, second.amplitude) == pytest.approx((60.0, 8.0, 6.0), abs=1e-3)
        assert result.r_squared == pytest.approx(1.0, abs=1e-9) and result.success and result.message == ""
        assert result.baseline == pytest.approx(5.0, abs=1e-3)

    def test_the_callers_components_are_not_modified(self):
        components = starts()

        result = fit_representative_spectrum(X, two_peaks(), components)

        assert components[0].center == 38.0 and components[0].lower_center is None and components[0].upper_center is None
        assert result.components[0] is not components[0]

    def test_curves_add_up_to_the_total_and_the_residual(self):
        y = two_peaks()

        result = fit_representative_spectrum(X, y, starts())

        assert set(result.component_curves) == {"A", "B"}
        assert result.total_fit == pytest.approx(result.baseline + result.component_curves["A"] + result.component_curves["B"])
        assert result.residual == pytest.approx(y - result.total_fit)

    def test_the_fitting_range_limits_the_data_in_either_order(self):
        for first, second in [(30.0, 70.0), (70.0, 30.0)]:
            result = fit_representative_spectrum(X, two_peaks(), starts(), first, second)

            assert result.x.min() >= 30.0 and result.x.max() <= 70.0 and result.x.size == result.y.size

    def test_unsorted_and_non_finite_input_is_handled(self, rng):
        order = rng.permutation(X.size)
        y = two_peaks()
        y[10] = np.nan

        result = fit_representative_spectrum(X[order], y[order], starts())

        assert np.all(np.diff(result.x) > 0) and result.x.size == X.size - 1
        assert result.components[0].center == pytest.approx(40.0, abs=1e-2)

    def test_uncertainties_are_reported_for_noisy_data(self, rng):
        y = two_peaks() + rng.normal(0.0, 0.1, X.size)

        result = fit_representative_spectrum(X, y, starts())

        assert len(result.component_errors) == 2
        for errors in result.component_errors:
            assert errors["center"] > 0.0 and errors["fwhm"] > 0.0 and errors["amplitude"] > 0.0 and errors["area"] > 0.0
            assert errors["mixing"] is None

    def test_labels_follow_the_reference_when_the_fit_swaps_the_components(self, rng):
        y = two_peaks() + rng.normal(0.0, 0.1, X.size)
        swapped = starts(62.0, 38.0)

        tracked = fit_representative_spectrum(X, y, swapped, reference_components=REFERENCE)
        normal = fit_representative_spectrum(X, y, starts(), reference_components=REFERENCE)

        assert [c.center for c in tracked.components] == pytest.approx([40.0, 60.0], abs=0.05)
        assert tracked.component_errors[0]["center"] == pytest.approx(normal.component_errors[0]["center"], rel=0.05)

    def test_without_label_tracking_the_start_order_is_kept(self):
        result = fit_representative_spectrum(X, two_peaks(), starts(62.0, 38.0), reference_components=REFERENCE, labeling="off")

        assert [c.center for c in result.components] == pytest.approx([60.0, 40.0], abs=0.05)

    def test_left_to_right_labelling(self):
        result = fit_representative_spectrum(X, two_peaks(), starts(62.0, 38.0), labeling="left_to_right")

        assert [c.center for c in result.components] == pytest.approx([40.0, 60.0], abs=0.05)

    def test_a_reference_of_the_wrong_length_is_ignored(self):
        result = fit_representative_spectrum(X, two_peaks(), starts(62.0, 38.0), reference_components=REFERENCE[:1])

        assert [c.center for c in result.components] == pytest.approx([60.0, 40.0], abs=0.05)

    def test_a_large_offset_is_handled(self):
        result = fit_representative_spectrum(X, two_peaks(offset=1000.0), starts())

        assert result.r_squared > 0.999999 and result.baseline == pytest.approx(1000.0, abs=1e-2)

    @pytest.mark.parametrize("mode", ["Linear", "Polynomial degree 2", "Quadratic"])
    def test_sloped_baselines(self, mode):
        y = two_peaks(offset=2.0) + 0.05 * (X - 50.0)

        result = fit_representative_spectrum(X, y, starts(), baseline_mode=mode)

        assert result.baseline[-1] - result.baseline[0] == pytest.approx(0.05 * 100.0, rel=0.01)
        assert result.r_squared > 0.99999

    def test_no_baseline(self):
        result = fit_representative_spectrum(X, gaussian(50.0, 8.0, 6.0), [Component("A", "Gaussian", 48.0, 5.0, 6.0)],
                                             baseline_mode="None")

        assert (result.baseline == 0.0).all() and result.components[0].amplitude == pytest.approx(8.0, abs=1e-3)

    def test_the_mixing_of_a_pseudo_voigt_is_fitted(self):
        eta = 0.3
        y = (1 - eta) * gaussian(50.0, 8.0, 6.0) + eta * 8.0 / (1.0 + (2.0 * (X - 50.0) / 6.0) ** 2)

        result = fit_representative_spectrum(X, y, [Component("A", "Pseudo-Voigt", 49.0, 5.0, 6.0)], baseline_mode="None")

        assert result.components[0].mixing == pytest.approx(eta, abs=0.02)
        assert result.component_errors[0]["mixing"] is not None

    def test_a_peak_outside_the_data_is_pushed_against_the_data_edge(self):
        result = fit_representative_spectrum(X, gaussian(50.0, 8.0, 6.0) + 1.0, [Component("A", "Gaussian", 20.0, 6.0, 8.0)])

        assert 0.0 <= result.components[0].center <= 100.0

    def test_no_components(self):
        with pytest.raises(ValueError, match="Define at least one component"):
            fit_representative_spectrum(X, two_peaks(), [])

    def test_too_few_points_in_the_range(self):
        with pytest.raises(ValueError, match="too few points"):
            fit_representative_spectrum(X, two_peaks(), starts(), 50.0, 50.1)

    def test_too_little_data(self):
        with pytest.raises(ValueError, match="five finite points"):
            fit_representative_spectrum(X[:3], two_peaks()[:3], starts())

    def test_an_unknown_baseline(self):
        with pytest.raises(ValueError, match="Unknown baseline"):
            fit_representative_spectrum(X, two_peaks(), starts(), baseline_mode="Cubic")

    def test_a_fit_that_runs_out_of_evaluations_is_reported(self):
        with pytest.raises(ValueError, match="Representative fit failed"):
            fit_representative_spectrum(X, two_peaks(), starts(), maximum_fev=1)

    @pytest.mark.parametrize("case", ["amplitudes_only", "everything_fixed"])
    def test_fits_without_any_bounded_parameter(self, case):
        if case == "amplitudes_only":
            components = [Component("A", "Gaussian", 40.0, 6.0, 5.0, True, True, False),
                          Component("B", "Gaussian", 60.0, 8.0, 5.0, True, True, False)]
            result = fit_representative_spectrum(X, two_peaks(), components)
            assert [c.amplitude for c in result.components] == pytest.approx([10.0, 6.0], abs=1e-3)
        else:
            fixed = Component("A", "Gaussian", 50.0, 5.0, 0.0, True, True, True)
            result = fit_representative_spectrum(X, np.full(X.size, 3.0), [fixed])
            assert result.r_squared == 0.0 and result.baseline == pytest.approx(3.0)


class TestRepairLabels:
    @pytest.fixture
    def maps(self):
        maps = [DeconvolutionResultMap((2, 3), 10), DeconvolutionResultMap((2, 3), 10)]
        components = [Component("A", "Gaussian", 40.0, 6.0), Component("B", "Gaussian", 60.0, 8.0)]
        for index, result_map in enumerate(maps):
            result_map.components = components
            result_map.peak_position[:] = 40.0 + 20.0 * index
            result_map.fwhm[:] = 6.0 + 2.0 * index
            result_map.peak_amplitude[:] = 10.0 - 4.0 * index
            result_map.fit_status[:] = "valid"
            result_map.mixing[:] = 0.1 * (index + 1)
        return maps

    @staticmethod
    def swap(maps, row, column):
        for name in _PER_COMPONENT_FIELDS:
            first, second = getattr(maps[0], name), getattr(maps[1], name)
            first[row, column], second[row, column] = second[row, column], first[row, column]

    def test_swapped_pixels_are_corrected_and_counted(self, maps):
        self.swap(maps, 0, 1)
        self.swap(maps, 1, 2)
        maps[1].fit_status[1, 2] = "low_r_squared"
        maps[0].error_message[1, 2] = "note"

        changed = repair_component_labels(maps)

        assert changed == 2
        assert maps[0].peak_position[0, 1] == 40.0 and maps[1].peak_position[0, 1] == 60.0
        assert maps[0].fwhm[1, 2] == 6.0 and maps[0].peak_amplitude[1, 2] == 10.0 and maps[0].mixing[1, 2] == pytest.approx(0.1)
        assert maps[0].fit_status[1, 2] == "low_r_squared" and maps[1].fit_status[1, 2] == "valid"
        assert maps[1].error_message[1, 2] == "note" and maps[0].error_message[1, 2] == ""

    def test_correct_pixels_are_left_alone_and_a_second_run_changes_nothing(self, maps):
        self.swap(maps, 0, 0)

        assert repair_component_labels(maps) == 1
        assert repair_component_labels(maps) == 0
        assert (maps[0].peak_position == 40.0).all() and (maps[1].peak_position == 60.0).all()

    def test_pixels_without_a_complete_fit_are_skipped(self, maps):
        self.swap(maps, 0, 0)
        maps[0].fwhm[0, 0] = np.nan

        assert repair_component_labels(maps) == 0
        assert maps[0].peak_position[0, 0] == 60.0

    def test_other_arrays_stay_in_place(self, maps):
        self.swap(maps, 0, 0)
        maps[0].r_squared[0, 0], maps[1].r_squared[0, 0] = 0.91, 0.92

        repair_component_labels(maps)

        assert (maps[0].r_squared[0, 0], maps[1].r_squared[0, 0]) == (0.91, 0.92)

    def test_labelling_can_be_switched_off(self, maps):
        self.swap(maps, 0, 0)

        assert repair_component_labels(maps, "off") == 0

    def test_a_missing_array_skips_just_that_field(self, maps):
        self.swap(maps, 0, 0)
        maps[1].peak_polarity = None

        assert repair_component_labels(maps) == 1
        assert maps[0].peak_position[0, 0] == 40.0

    @pytest.mark.parametrize("count", [0, 1])
    def test_fewer_than_two_maps(self, maps, count):
        assert repair_component_labels(maps[:count]) == 0

    def test_a_component_count_that_does_not_match_the_maps(self, maps):
        maps[0].components = maps[0].components[:1]

        assert repair_component_labels(maps) == 0

    def test_three_components_in_a_cycle(self):
        components = [Component("A", "Gaussian", 20.0, 4.0), Component("B", "Gaussian", 50.0, 4.0), Component("C", "Gaussian", 80.0, 4.0)]
        maps = [DeconvolutionResultMap((1, 1), 5) for _ in range(3)]
        for result_map, found in zip(maps, (80.0, 20.0, 50.0)):
            result_map.components = components
            result_map.peak_position[0, 0] = found
            result_map.fwhm[0, 0] = 4.0
            result_map.peak_amplitude[0, 0] = found / 10.0
            result_map.fit_status[0, 0] = "valid"

        assert repair_component_labels(maps) == 1
        assert [m.peak_position[0, 0] for m in maps] == [20.0, 50.0, 80.0]
        assert [m.peak_amplitude[0, 0] for m in maps] == [2.0, 5.0, 8.0]


class TestSeeding:
    def test_no_seed_returns_the_same_components(self):
        components = starts()

        assert _seed_components_from_previous(components, None) is components
        assert _seed_components_from_previous(components, []) is components

    def test_centres_and_widths_are_replaced_and_the_rest_is_kept(self):
        components = starts()

        seeded = _seed_components_from_previous(components, [(41.0, 6.5), (59.0, 7.5)])

        assert [(c.center, c.fwhm) for c in seeded] == [(41.0, 6.5), (59.0, 7.5)]
        assert seeded[0].amplitude == 8.0 and seeded[0].name == "A"
        assert components[0].center == 38.0

    def test_a_short_seed_leaves_the_remaining_components(self):
        components = starts()

        seeded = _seed_components_from_previous(components, [(41.0, 6.5)])

        assert seeded[0].center == 41.0 and seeded[1] is components[1]


class TestAmplitudeScaling:
    def local_range(self, y):
        return float(np.max(y) - np.percentile(y, 10))

    def test_the_strongest_free_component_is_matched_to_the_pixel_range(self):
        y = two_peaks() * 3.0
        components = [Component(amplitude=10.0), Component(amplitude=5.0)]

        scaled = _scale_amplitudes_to_pixel(components, X, y, None, None)

        factor = self.local_range(y) / 10.0
        assert [c.amplitude for c in scaled] == pytest.approx([10.0 * factor, 5.0 * factor])
        assert components[0].amplitude == 10.0

    def test_upper_bounds_grow_but_never_shrink(self):
        big = _scale_amplitudes_to_pixel([Component(amplitude=1.0, upper_amplitude=20.0), Component(amplitude=1.0)], X, two_peaks(), None, None)
        small = _scale_amplitudes_to_pixel([Component(amplitude=1000.0, upper_amplitude=2000.0)], X, two_peaks(), None, None)

        assert big[0].upper_amplitude > 20.0 and big[1].upper_amplitude is None
        assert small[0].upper_amplitude == 2000.0 and small[0].amplitude < 1000.0

    def test_fixed_amplitudes_are_not_scaled_and_do_not_set_the_scale(self):
        components = [Component(amplitude=100.0, fixed_amplitude=True), Component(amplitude=5.0)]

        scaled = _scale_amplitudes_to_pixel(components, X, two_peaks(), None, None)

        assert scaled[0] is components[0]
        assert scaled[1].amplitude == pytest.approx(self.local_range(two_peaks()))

    def test_the_fitting_range_decides_the_signal_range(self):
        y = two_peaks()
        components = [Component(amplitude=1.0)]

        full = _scale_amplitudes_to_pixel(components, X, y, None, None)[0].amplitude
        window = _scale_amplitudes_to_pixel(components, X, y, 70.0, 100.0)[0].amplitude

        assert window < full

    @pytest.mark.parametrize("case", ["flat", "all_fixed", "too_short", "bad_x"])
    def test_cases_that_cannot_be_scaled_return_the_input(self, case):
        components = [Component(amplitude=1.0)]
        x, y, roi = X, two_peaks(), (None, None)
        if case == "flat":
            y = np.full(X.size, 4.0)
        elif case == "all_fixed":
            components = [Component(amplitude=1.0, fixed_amplitude=True)]
        elif case == "too_short":
            roi = (50.0, 50.2)
        else:
            x, y = X[:3], y[:3]

        assert _scale_amplitudes_to_pixel(components, x, y, *roi) is components

    def test_a_zero_amplitude_reference_cannot_be_scaled(self):
        components = [Component(amplitude=0.0)]

        assert _scale_amplitudes_to_pixel(components, X, two_peaks(), None, None) is components
