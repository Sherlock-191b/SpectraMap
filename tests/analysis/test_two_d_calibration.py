# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Per-pixel spectral-axis calibration for 2D maps."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis import two_d_calibration as module
from spectramap.analysis.two_d_calibration import (
    _fit_local_center,
    _validate_spectrum,
    calibrate_dataset,
    create_calibrated_fitting_dataset,
    create_empty_calibration_map,
    find_reference_peak_in_range,
    find_reference_peak_position,
    find_strongest_full_spectrum_peak,
)

AXIS = np.linspace(100.0, 300.0, 401)
METHOD_NONE = "None / Raw relative axis"
METHOD_RAYLEIGH = "Rayleigh zero-reference"
METHOD_PEAK = "Known reference peak"
METHOD_RANGE = "Known reference within a range"


def spectrum(centre=200.13, height=100.0, sigma=3.0, slope=0.0, noise=0.0, seed=0, axis=AXIS):
    y = height * np.exp(-0.5 * ((axis - centre) / sigma) ** 2) + 5.0 + slope * (axis - 200.0)
    if noise:
        y = y + np.random.default_rng(seed).normal(0.0, noise, axis.size)
    return y


SHIFTS = np.array([[-5.0, 0.0, 5.0], [2.5, -2.5, 7.5]])


def make_dataset(shifts=SHIFTS, noise=0.3):
    rows, columns = shifts.shape
    cube = np.zeros((rows, columns, AXIS.size))
    for row in range(rows):
        for column in range(columns):
            cube[row, column] = spectrum(200.0 + shifts[row, column], noise=noise, seed=row * 10 + column)
    return SimpleNamespace(
        spectral_axis=AXIS, spectra=cube, source_files={"spectra": "map.txt"},
        metadata=SimpleNamespace(size_y=rows, size_x=columns))


class TestValidateSpectrum:
    def test_returns_float_arrays(self):
        x, y = _validate_spectrum([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])

        assert x.dtype == y.dtype == float

    def test_a_descending_axis_is_reversed_together_with_the_data(self):
        x, y = _validate_spectrum([5, 4, 3, 2, 1], [50, 40, 30, 20, 10])

        assert x.tolist() == [1, 2, 3, 4, 5] and y.tolist() == [10, 20, 30, 40, 50]

    @pytest.mark.parametrize("x, y, message", [
        ([1, 2, 3, 4, 5], [1, 2, 3, 4], "equal length"),
        ([1, 2, 3, 4], [1, 2, 3, 4], "five points"),
        ([1, 2, np.nan, 4, 5], [1, 2, 3, 4, 5], "X values must be finite"),
        ([1, 2, 3, 4, 5], [1, 2, np.inf, 4, 5], "Y values must be finite"),
        ([1, 2, 4, 3, 5], [1, 2, 3, 4, 5], "strictly monotonic"),
        ([1, 2, 2, 3, 4], [1, 2, 3, 4, 5], "strictly monotonic"),
    ])
    def test_bad_input(self, x, y, message):
        with pytest.raises(ValueError, match=message):
            _validate_spectrum(x, y)


class TestFitLocalCenter:
    def test_refines_a_peak_between_samples(self):
        y = spectrum(centre=200.13)

        assert _fit_local_center(AXIS, y, int(np.argmax(y))) == pytest.approx(200.13, abs=0.05)

    def test_a_valley_keeps_the_sample_position(self):
        y = -spectrum()
        index = int(np.argmin(y))

        assert _fit_local_center(AXIS, y, index) == AXIS[index]

    def test_a_vertex_outside_the_window_keeps_the_sample_position(self):
        x = np.arange(10.0)

        assert _fit_local_center(x, -(x - 50.0) ** 2, 2) == 2.0

    def test_a_peak_at_the_start_of_the_axis(self):
        assert np.isfinite(_fit_local_center(AXIS, spectrum(centre=100.0), 0))


class TestStrongestPeak:
    def test_position_and_prominence(self):
        centre, prominence = find_strongest_full_spectrum_peak(AXIS, spectrum())

        assert centre == pytest.approx(200.13, abs=0.05)
        assert prominence == pytest.approx(100.0, rel=0.02)

    def test_the_tallest_peak_wins(self):
        y = spectrum() + 150.0 * np.exp(-0.5 * ((AXIS - 250.0) / 3.0) ** 2)

        assert find_strongest_full_spectrum_peak(AXIS, y)[0] == pytest.approx(250.0, abs=0.05)

    def test_a_descending_axis_gives_the_same_answer(self):
        assert find_strongest_full_spectrum_peak(AXIS[::-1], spectrum()[::-1]) == pytest.approx(
            find_strongest_full_spectrum_peak(AXIS, spectrum()))

    @pytest.mark.parametrize("y", [np.ones(401), np.linspace(0.0, 10.0, 401)])
    def test_a_spectrum_without_peaks_is_reported_as_a_value_error(self, y):
        with pytest.raises(ValueError, match="No peak"):
            find_strongest_full_spectrum_peak(AXIS, y)


class TestReferencePeakPosition:
    @pytest.fixture
    def two_bands(self):
        return spectrum(centre=200.0) + 60.0 * np.exp(-0.5 * ((AXIS - 215.0) / 3.0) ** 2)

    def test_picks_the_peak_closest_to_the_expected_position(self, two_bands):
        assert find_reference_peak_position(AXIS, two_bands, 214.0, 20.0) == pytest.approx(215.0, abs=0.1)
        assert find_reference_peak_position(AXIS, two_bands, 201.0, 20.0) == pytest.approx(200.0, abs=0.1)

    def test_a_negative_tolerance_is_used_as_its_absolute_value(self, two_bands):
        assert find_reference_peak_position(AXIS, two_bands, 214.0, -20.0) == pytest.approx(215.0, abs=0.1)

    def test_a_search_region_with_too_few_points(self):
        with pytest.raises(ValueError, match="too few points"):
            find_reference_peak_position(AXIS, spectrum(), 200.0, 0.4)

    def test_without_a_local_maximum_the_largest_sample_is_refined(self):
        centre = find_reference_peak_position(AXIS, np.linspace(0.0, 10.0, 401), 200.0, 10.0)

        assert 190.0 <= centre <= 210.0


class TestEmptyCalibrationMap:
    def test_everything_starts_unprocessed(self):
        empty = create_empty_calibration_map(SimpleNamespace(size_y=2, size_x=3), METHOD_RANGE)

        assert empty.method == METHOD_RANGE
        assert empty.offset.shape == empty.reference_position.shape == (2, 3)
        assert np.isnan(empty.offset).all() and np.isnan(empty.reference_position).all()
        assert (empty.status == "not_processed").all() and (empty.error_message == "").all()


class TestReferencePeakInRange:
    def test_finds_the_band(self):
        assert find_reference_peak_in_range(AXIS, spectrum(), 180.0, 220.0) == pytest.approx(200.13, abs=0.05)

    def test_a_sloping_baseline_and_noise_do_not_move_it(self):
        y = spectrum(slope=0.2, noise=0.3)

        assert find_reference_peak_in_range(AXIS, y, 180.0, 220.0) == pytest.approx(200.13, abs=0.15)

    def test_a_descending_axis(self):
        assert find_reference_peak_in_range(AXIS[::-1], spectrum()[::-1], 180.0, 220.0) == pytest.approx(
            200.13, abs=0.05)

    def test_only_the_interval_is_searched(self):
        y = spectrum() + 300.0 * np.exp(-0.5 * ((AXIS - 150.0) / 3.0) ** 2)

        assert find_reference_peak_in_range(AXIS, y, 180.0, 220.0) == pytest.approx(200.13, abs=0.05)

    def test_a_much_smaller_neighbour_is_not_ambiguous(self):
        y = spectrum() + 60.0 * np.exp(-0.5 * ((AXIS - 225.0) / 3.0) ** 2)

        assert find_reference_peak_in_range(AXIS, y, 180.0, 240.0) == pytest.approx(200.13, abs=0.1)

    def test_competing_peaks_are_refused(self):
        y = spectrum() + 90.0 * np.exp(-0.5 * ((AXIS - 225.0) / 3.0) ** 2)

        with pytest.raises(ValueError, match="competing peaks"):
            find_reference_peak_in_range(AXIS, y, 180.0, 240.0)

    def test_the_ambiguity_ratio_can_be_relaxed(self):
        y = spectrum() + 90.0 * np.exp(-0.5 * ((AXIS - 225.0) / 3.0) ** 2)

        found = find_reference_peak_in_range(AXIS, y, 180.0, 240.0, ambiguity_prominence_ratio=1.0)

        assert found == pytest.approx(200.13, abs=0.1)

    def test_noise_does_not_pass_a_strict_snr_requirement(self):
        noise = np.random.default_rng(0).normal(0.0, 1.0, AXIS.size)

        with pytest.raises(ValueError, match="No supported reference peak"):
            find_reference_peak_in_range(AXIS, noise, 180.0, 220.0, minimum_reference_snr=50.0)

    def test_a_peak_that_is_too_narrow_for_the_width_requirement(self):
        with pytest.raises(ValueError, match="No supported reference peak"):
            find_reference_peak_in_range(AXIS, spectrum(), 180.0, 220.0, minimum_width_points=100.0)

    @pytest.mark.parametrize("centre", [195.8, 214.0])
    def test_a_peak_on_the_edge_of_the_interval_is_refused(self, centre):
        with pytest.raises(ValueError, match="too close to the search boundary"):
            find_reference_peak_in_range(AXIS, spectrum(centre=centre, sigma=1.0), 195.0, 215.0)

    def test_the_interval_needs_seven_samples(self):
        with pytest.raises(ValueError, match="seven"):
            find_reference_peak_in_range(AXIS, spectrum(), 199.0, 201.0)

    @pytest.mark.parametrize("lower, upper", [(220.0, 180.0), (200.0, 200.0), (np.nan, 220.0), (180.0, np.inf)])
    def test_the_interval_must_be_ordered_and_finite(self, lower, upper):
        with pytest.raises(ValueError, match="finite and less than"):
            find_reference_peak_in_range(AXIS, spectrum(), lower, upper)

    @pytest.mark.parametrize("option, value, message", [
        ("minimum_prominence_ratio", 1.5, "between 0 and 1"),
        ("minimum_prominence_ratio", -0.1, "between 0 and 1"),
        ("minimum_width_points", 0.0, "width must be positive"),
        ("minimum_reference_snr", -1.0, "SNR must be positive"),
        ("ambiguity_prominence_ratio", 0.0, r"\(0, 1\]"),
        ("ambiguity_prominence_ratio", 1.5, r"\(0, 1\]"),
    ])
    def test_option_ranges(self, option, value, message):
        with pytest.raises(ValueError, match=message):
            find_reference_peak_in_range(AXIS, spectrum(), 180.0, 220.0, **{option: value})


class TestCalibrateDataset:
    def test_the_raw_axis_method_changes_nothing(self):
        result = calibrate_dataset(make_dataset(), METHOD_NONE)

        assert (result.offset == 0.0).all() and (result.reference_position == 0.0).all()
        assert (result.status == "valid").all()

    def test_a_known_reference_in_a_range_gives_per_pixel_offsets(self):
        result = calibrate_dataset(
            make_dataset(), METHOD_RANGE, known_reference_position=200.0,
            reference_minimum=185.0, reference_maximum=225.0)

        assert (result.status == "valid").all()
        assert result.offset == pytest.approx(-SHIFTS, abs=0.1)
        assert result.reference_position == pytest.approx(200.0 + SHIFTS, abs=0.1)

    def test_rayleigh_with_a_range_moves_each_peak_to_zero(self):
        result = calibrate_dataset(
            make_dataset(), METHOD_RAYLEIGH, reference_minimum=185.0, reference_maximum=225.0)

        assert result.offset == pytest.approx(-(200.0 + SHIFTS), abs=0.1)

    def test_rayleigh_without_a_range_uses_the_strongest_peak(self):
        result = calibrate_dataset(make_dataset(), METHOD_RAYLEIGH)

        assert (result.status == "valid").all()
        assert result.offset == pytest.approx(-(200.0 + SHIFTS), abs=0.1)

    def test_the_legacy_reference_peak_interface(self):
        result = calibrate_dataset(
            make_dataset(), METHOD_PEAK, reference_peak=SimpleNamespace(x_position=200.0),
            known_reference_position=200.0, search_tolerance=15.0)

        assert result.offset == pytest.approx(-SHIFTS, abs=0.1)

    def test_the_legacy_interface_prefers_the_raw_position(self):
        peak = SimpleNamespace(x_position=0.0, raw_x_position=200.0)

        result = calibrate_dataset(
            make_dataset(), METHOD_PEAK, reference_peak=peak, known_reference_position=200.0)

        assert (result.status == "valid").all()

    def test_a_calibrated_axis_puts_the_peaks_on_the_known_position(self):
        dataset = make_dataset()
        result = calibrate_dataset(
            dataset, METHOD_RANGE, known_reference_position=200.0,
            reference_minimum=185.0, reference_maximum=225.0)

        for row in range(2):
            for column in range(3):
                axis = AXIS + result.offset[row, column]
                assert axis[np.argmax(dataset.spectra[row, column])] == pytest.approx(200.0, abs=0.6)

    def test_one_bad_pixel_does_not_stop_the_others(self):
        dataset = make_dataset()
        dataset.spectra[0, 0] = np.linspace(0.0, 10.0, AXIS.size)

        result = calibrate_dataset(
            dataset, METHOD_RANGE, known_reference_position=200.0,
            reference_minimum=185.0, reference_maximum=225.0)

        assert result.status[0, 0] == "failed"
        assert "No supported reference peak" in result.error_message[0, 0]
        assert np.isnan(result.offset[0, 0]) and np.isnan(result.reference_position[0, 0])
        assert (result.status.ravel()[1:] == "valid").all()
        assert (result.error_message.ravel()[1:] == "").all()

    def test_an_offset_limit_fails_the_pixels_beyond_it(self):
        result = calibrate_dataset(
            make_dataset(), METHOD_RANGE, known_reference_position=200.0,
            reference_minimum=185.0, reference_maximum=225.0, maximum_absolute_offset=3.0)

        assert (result.status == np.where(np.abs(SHIFTS) <= 3.0, "valid", "failed")).all()
        assert "exceeds" in result.error_message[0, 0]

    def test_a_range_method_without_a_range_fails_every_pixel(self):
        result = calibrate_dataset(make_dataset(), METHOD_RANGE, known_reference_position=200.0)

        assert (result.status == "failed").all()
        assert (result.error_message == "A reference interval is required.").all()

    def test_a_pixel_without_a_peak_is_recorded_as_failed_in_full_spectrum_mode(self):
        dataset = make_dataset()
        dataset.spectra[0, 0] = np.linspace(0.0, 10.0, AXIS.size)

        result = calibrate_dataset(dataset, METHOD_RAYLEIGH)

        assert result.status[0, 0] == "failed"

    @pytest.mark.parametrize("kwargs, message", [
        (dict(method="Mystery"), "Unknown calibration method"),
        (dict(method=METHOD_RANGE, reference_minimum=185.0, known_reference_position=200.0), "Supply both"),
        (dict(method=METHOD_RANGE, reference_minimum=225.0, reference_maximum=185.0,
              known_reference_position=200.0), "less than reference maximum"),
        (dict(method=METHOD_RANGE, reference_minimum=199.0, reference_maximum=201.0,
              known_reference_position=200.0), "seven"),
        (dict(method=METHOD_RANGE, reference_minimum=185.0, reference_maximum=225.0), "known reference position"),
        (dict(method=METHOD_RANGE, reference_minimum=185.0, reference_maximum=225.0,
              known_reference_position=np.nan), "must be finite"),
        (dict(method=METHOD_PEAK, known_reference_position=200.0), "reference peak is required"),
        (dict(method=METHOD_PEAK, known_reference_position=200.0,
              reference_peak=SimpleNamespace(x_position=200.0), search_tolerance=0.0), "invalid"),
        (dict(method=METHOD_NONE, maximum_absolute_offset=0.0), "must be positive"),
        (dict(method=METHOD_NONE, maximum_absolute_offset=np.nan), "must be positive"),
    ])
    def test_bad_settings_are_rejected_before_any_pixel_is_processed(self, kwargs, message):
        with pytest.raises(ValueError, match="(?i)" + message):
            calibrate_dataset(make_dataset(), **kwargs)

    def test_the_data_must_match_the_metadata(self):
        dataset = make_dataset()
        dataset.metadata = SimpleNamespace(size_y=3, size_x=3)

        with pytest.raises(ValueError, match="does not match metadata"):
            calibrate_dataset(dataset, METHOD_NONE)


class TestCalibratedFittingDataset:
    @pytest.fixture
    def built(self, monkeypatch):
        class Recorder:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        monkeypatch.setattr(module, "CalibratedSpectralDataset", Recorder)
        dataset = make_dataset()
        calibration = SimpleNamespace(
            offset=np.array([[1.0, 2.0, np.nan], [4.0, -3.0, 6.0]]),
            status=np.array([["valid", "failed", "valid"], ["valid", "valid", "valid"]], dtype=object),
        )
        return dataset, calibration, create_calibrated_fitting_dataset(dataset, calibration)

    def test_valid_pixels_get_their_own_shifted_axis(self, built):
        _, _, calibrated = built

        assert calibrated.calibrated_axes.shape == (2, 3, AXIS.size)
        assert calibrated.calibrated_axes[0, 0] == pytest.approx(AXIS + 1.0)
        assert calibrated.calibrated_axes[1, 1] == pytest.approx(AXIS - 3.0)

    def test_failed_and_non_finite_pixels_keep_the_raw_axis(self, built):
        _, _, calibrated = built

        assert calibrated.calibrated_axes[0, 1] == pytest.approx(AXIS)
        assert calibrated.calibrated_axes[0, 2] == pytest.approx(AXIS)

    def test_data_is_not_resampled(self, built):
        dataset, calibration, calibrated = built

        assert calibrated.spectra is not None and calibrated.spectra.shape == dataset.spectra.shape
        assert calibrated.spectra == pytest.approx(dataset.spectra)
        assert calibrated.calibration_map is calibration
        assert calibrated.metadata is dataset.metadata

    def test_the_raw_axis_and_source_files_are_copies(self, built):
        dataset, _, calibrated = built

        calibrated.raw_spectral_axis[0] = -1.0
        calibrated.source_files["extra"] = "x"

        assert dataset.spectral_axis[0] == 100.0 and "extra" not in dataset.source_files

    def test_spectra_must_be_three_dimensional(self):
        dataset = SimpleNamespace(spectral_axis=AXIS, spectra=np.zeros((4, AXIS.size)), source_files={})

        with pytest.raises(ValueError, match="size_y, size_x, size_graph"):
            create_calibrated_fitting_dataset(dataset, SimpleNamespace(offset=np.zeros((2, 2)), status=None))
