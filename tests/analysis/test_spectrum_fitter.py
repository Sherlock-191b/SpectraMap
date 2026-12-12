# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Single-spectrum peak fitting (the engine behind the 2D pixel fits)."""

import numpy as np
import pytest

from spectramap.analysis.fitting_models import peak_area
from spectramap.analysis.spectrum_fitter import (
    detect_primary_peak,
    estimate_peak_width,
    fit_single_spectrum,
)

MODELS = ["Gaussian", "Lorentzian", "Pseudo-Voigt"]


@pytest.fixture
def clean_peak(make_spectrum):
    """One Gaussian (height 10, centre 50, FWHM 6) on a flat baseline of 3."""
    return make_spectrum([("gaussian", 50.0, 6.0, 10.0)], baseline=3.0, noise=0.05)


class TestDetectPrimaryPeak:
    def test_finds_position_height_and_width(self, clean_peak):
        x, y = clean_peak

        peak = detect_primary_peak(x, y, {})

        assert peak["peak_position"] == pytest.approx(50.0, abs=0.2)
        assert peak["peak_amplitude"] == pytest.approx(10.0, abs=0.3)
        assert peak["initial_fwhm"] == pytest.approx(6.0, abs=0.5)
        assert peak["detection_baseline"] == pytest.approx(3.0, abs=0.1)
        assert x[peak["left_index"]] < 50.0 < x[peak["right_index"]]

    def test_chooses_the_most_prominent_peak(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 4.0, 5.0), ("gaussian", 70.0, 4.0, 12.0)])

        assert detect_primary_peak(x, y, {})["peak_position"] == pytest.approx(70.0, abs=0.2)

    def test_flat_data_has_no_peak(self):
        with pytest.raises(ValueError, match="No meaningful local peak"):
            detect_primary_peak(np.arange(50.0), np.full(50, 4.0), {})

    def test_decreasing_axis(self, clean_peak):
        x, y = clean_peak

        peak = detect_primary_peak(x[::-1], y[::-1], {})

        assert peak["peak_position"] == pytest.approx(50.0, abs=0.2)

    @pytest.mark.parametrize("x, y, message", [
        (np.arange(8.0), np.arange(8.0), "nine"),
        (np.arange(10.0), np.arange(9.0), "same length"),
        (np.r_[np.arange(9.0), np.nan], np.arange(10.0), "X values"),
        (np.arange(10.0), np.r_[np.arange(9.0), np.inf], "Y values"),
        (np.r_[np.arange(5.0), 4.0, np.arange(6.0, 10.0)], np.arange(10.0), "duplicates"),
        (np.r_[0.0, 2.0, 1.0, np.arange(3.0, 10.0)], np.arange(10.0), "monotonic"),
    ])
    def test_invalid_input(self, x, y, message):
        with pytest.raises(ValueError, match=message):
            detect_primary_peak(x, y, {})


class TestEstimatePeakWidth:
    def test_width_near_a_known_peak(self, clean_peak):
        x, y = clean_peak

        assert estimate_peak_width(x, y, 50.0) == pytest.approx(6.0, abs=0.5)

    def test_position_far_from_any_data_gives_four_spacings(self, clean_peak):
        x, y = clean_peak

        assert estimate_peak_width(x, y, 1000.0) == pytest.approx(0.4)

    def test_width_is_never_below_two_spacings(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 0.05, 10.0)])

        assert estimate_peak_width(x, y, 50.0) >= 0.2 - 1e-12


class TestRecoveringKnownPeaks:
    @pytest.mark.parametrize("shape, model", [("gaussian", "Gaussian"), ("lorentzian", "Lorentzian")])
    def test_pure_shapes(self, make_spectrum, shape, model):
        x, y = make_spectrum([(shape, 50.0, 6.0, 10.0)], baseline=5.0, noise=0.05)

        result = fit_single_spectrum(x, y, model)

        assert result.fit_status == "valid"
        assert result.peak_position == pytest.approx(50.0, abs=0.05)
        assert result.peak_amplitude == pytest.approx(10.0, rel=0.02)
        assert result.fwhm == pytest.approx(6.0, rel=0.03)
        assert result.baseline == pytest.approx(5.0, abs=0.1)
        assert result.peak_intensity == pytest.approx(15.0, rel=0.02)
        assert result.r_squared > 0.99
        assert result.peak_polarity == 1
        assert result.fit_source == "automatic"

    @pytest.mark.parametrize("model", MODELS)
    def test_area_matches_the_analytical_value(self, clean_peak, model):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, model)

        assert result.peak_area == pytest.approx(
            peak_area(model, result.peak_amplitude, result.fwhm, result.mixing or 0.5))

    def test_gaussian_area_is_close_to_the_true_area(self, clean_peak):
        x, y = clean_peak
        true_area = 10.0 * 6.0 * np.sqrt(np.pi / (4 * np.log(2)))

        assert fit_single_spectrum(x, y, "Gaussian").peak_area == pytest.approx(true_area, rel=0.02)

    @pytest.mark.parametrize("model", MODELS)
    def test_uncertainties_are_reported(self, clean_peak, model):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, model)

        assert result.peak_position_error > 0
        assert result.peak_amplitude_error > 0
        assert result.fwhm_error > 0
        assert result.peak_area_error > 0

    def test_pseudo_voigt_recovers_the_mixing(self, make_spectrum):
        eta = 0.3
        x, lorentz = make_spectrum([("lorentzian", 50.0, 6.0, eta * 10.0)])
        _, gauss = make_spectrum([("gaussian", 50.0, 6.0, (1 - eta) * 10.0)])
        y = lorentz + gauss + 2.0 + np.random.default_rng(7).normal(0, 0.03, x.size)

        result = fit_single_spectrum(x, y, "Pseudo-Voigt")

        assert result.fit_status == "valid"
        assert result.mixing == pytest.approx(eta, abs=0.1)
        assert result.fwhm == pytest.approx(6.0, rel=0.05)
        assert result.mixing_error is not None

    def test_two_parameter_models_have_no_mixing(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian")

        assert result.mixing is None
        assert result.mixing_error is None

    def test_linear_baseline(self, make_spectrum):
        x, peak = make_spectrum([("gaussian", 50.0, 6.0, 10.0)])
        y = 2.0 + 0.05 * x + peak + np.random.default_rng(3).normal(0, 0.03, x.size)

        result = fit_single_spectrum(x, y, "Gaussian", {"baseline_type": "Linear"})

        assert result.baseline_type == "Linear"
        assert result.baseline == pytest.approx(2.0 + 0.05 * 50.0, abs=0.1)
        assert result.baseline_slope == pytest.approx(0.05, abs=0.01)

    def test_no_baseline(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)], noise=0.03)

        result = fit_single_spectrum(x, y, "Gaussian", {"baseline_type": "None"})

        assert result.fit_status == "valid"
        assert result.baseline is None
        assert result.peak_amplitude == pytest.approx(10.0, rel=0.02)

    def test_decreasing_axis_gives_the_same_peak(self, clean_peak):
        x, y = clean_peak

        forward = fit_single_spectrum(x, y, "Gaussian")
        backward = fit_single_spectrum(x[::-1], y[::-1], "Gaussian")

        assert backward.peak_position == pytest.approx(forward.peak_position, abs=1e-6)
        assert backward.fwhm == pytest.approx(forward.fwhm, abs=1e-6)


class TestFittedCurve:
    def test_curve_follows_the_data_inside_the_fit_window(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian")
        inside = np.isfinite(result.fitted_curve)

        assert result.fitted_curve.shape == y.shape
        assert inside.any() and not inside.all()
        assert x[inside].min() >= result.fit_minimum - 1e-9
        assert x[inside].max() <= result.fit_maximum + 1e-9
        assert np.max(np.abs(result.fitted_curve[inside] - y[inside])) < 0.4

    def test_curve_can_be_switched_off(self, clean_peak):
        x, y = clean_peak

        assert fit_single_spectrum(x, y, "Gaussian", {"return_fitted_curve": False}).fitted_curve is None

    def test_roi_limits_the_curve(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"roi_minimum": 40.0, "roi_maximum": 60.0})
        inside = np.isfinite(result.fitted_curve)

        assert x[inside].min() >= 40.0 - 1e-9 and x[inside].max() <= 60.0 + 1e-9
        assert result.fit_minimum >= 40.0 - 1e-9 and result.fit_maximum <= 60.0 + 1e-9

    def test_reversed_roi_limits_are_swapped(self, clean_peak):
        x, y = clean_peak

        normal = fit_single_spectrum(x, y, "Gaussian", {"roi_minimum": 40.0, "roi_maximum": 60.0})
        swapped = fit_single_spectrum(x, y, "Gaussian", {"roi_minimum": 60.0, "roi_maximum": 40.0})

        assert swapped.peak_position == pytest.approx(normal.peak_position)

    def test_roi_that_misses_the_peak(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"roi_minimum": 0.0, "roi_maximum": 10.0})

        assert result.fit_status == "fit_failed"
        assert "does not intersect" in result.error_message


class TestDirections:
    def test_dip_with_the_negative_direction(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, -8.0)], baseline=10.0, noise=0.05)

        result = fit_single_spectrum(x, y, "Gaussian", {"peak_direction": "Negative only"})

        assert result.fit_status == "valid"
        assert result.peak_polarity == -1
        assert result.peak_amplitude == pytest.approx(-8.0, rel=0.03)
        assert result.baseline == pytest.approx(10.0, abs=0.1)
        assert result.peak_intensity == pytest.approx(2.0, abs=0.2)
        assert result.peak_area < 0
        assert float(np.nanmin(result.fitted_curve)) < 5.0

    def test_dip_is_not_a_peak_in_positive_mode(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, -8.0)], baseline=0.0, noise=0.05)

        result = fit_single_spectrum(x, y, "Gaussian")

        assert result.fit_status == "fit_failed"
        assert result.peak_position is None

    def test_automatic_direction_picks_a_dip(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, -8.0)], baseline=10.0, noise=0.05)

        result = fit_single_spectrum(x, y, "Gaussian", {"peak_direction": "Positive and negative"})

        assert result.peak_polarity == -1
        assert result.peak_amplitude == pytest.approx(-8.0, rel=0.03)

    def test_automatic_direction_picks_a_peak(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"peak_direction": "both"})

        assert result.peak_polarity == 1

    def test_unknown_direction(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"peak_direction": "sideways"})

        assert result.fit_status == "fit_failed"
        assert "Unknown peak direction" in result.error_message


class TestTargetPeak:
    @pytest.fixture
    def two_peaks(self, make_spectrum):
        return make_spectrum(
            [("gaussian", 30.0, 4.0, 12.0), ("gaussian", 70.0, 4.0, 6.0)], baseline=1.0, noise=0.05)

    def test_default_is_the_strongest_peak(self, two_peaks):
        x, y = two_peaks

        assert fit_single_spectrum(x, y, "Gaussian").peak_position == pytest.approx(30.0, abs=0.1)

    def test_target_selects_the_other_peak(self, two_peaks):
        x, y = two_peaks

        result = fit_single_spectrum(x, y, "Gaussian", {"target_peak_position": 70.0})

        assert result.fit_status == "valid"
        assert result.peak_position == pytest.approx(70.0, abs=0.1)
        assert result.peak_amplitude == pytest.approx(6.0, rel=0.05)

    def test_target_outside_the_axis(self, two_peaks):
        x, y = two_peaks

        result = fit_single_spectrum(x, y, "Gaussian", {"target_peak_position": 500.0})

        assert result.fit_status == "fit_failed"
        assert "outside the spectral axis" in result.error_message

    def test_a_fit_that_drifts_away_from_the_target_is_rejected(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(
            x, y, "Gaussian", {"target_peak_position": 52.0, "maximum_target_shift": 0.5})

        assert result.fit_status == "no_peak"
        assert "moved away" in result.error_message

    def test_skip_detection_needs_a_position(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"skip_automatic_peak_detection": True})

        assert result.fit_status == "fit_failed"
        assert "approved peak position" in result.error_message

    def test_skip_detection_with_a_position(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(
            x, y, "Gaussian", {"skip_automatic_peak_detection": True, "initial_peak_position": 50.0})

        assert result.fit_status == "valid"
        assert result.peak_position == pytest.approx(50.0, abs=0.1)


class TestSeededRefits:
    def test_seeded_refit_starts_from_the_users_seed(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(
            x, y, "Gaussian",
            {"user_seeded_refit": True, "initial_peak_position": 50.5, "initial_fwhm": 5.0})

        assert result.fit_status == "valid"
        assert result.peak_position == pytest.approx(50.0, abs=0.1)
        assert result.detected_peak_position == 50.5
        assert result.initial_fwhm == 5.0

    @pytest.mark.parametrize("settings, message", [
        ({"user_seeded_refit": True}, "seed"),
        ({"user_seeded_refit": True, "initial_peak_position": 50.0}, "seed"),
        ({"user_seeded_refit": True, "initial_peak_position": 50.0, "initial_fwhm": 0.0}, "seed"),
        ({"user_seeded_refit": True, "initial_peak_position": 500.0, "initial_fwhm": 5.0}, "outside"),
    ])
    def test_incomplete_or_invalid_seeds(self, clean_peak, settings, message):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", settings)

        assert result.fit_status == "fit_failed"
        assert message in result.error_message.lower()

    def test_fast_mode_with_seeds(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(
            x, y, "Gaussian", {"fast_mode": True, "initial_peak_position": 50.0, "initial_fwhm": 6.0})

        assert result.fit_status == "valid"
        assert result.peak_position == pytest.approx(50.0, abs=0.1)
        assert result.fwhm == pytest.approx(6.0, rel=0.05)


class TestFixedParameters:
    def test_fixed_width_is_kept_exactly(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"fixed_parameters": {"fwhm": 6.0}})

        assert result.fwhm == 6.0
        assert result.fwhm_error is None
        assert result.peak_position_error is not None

    def test_fixed_centre_is_kept_exactly(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"fixed_parameters": {"center": 50.0}})

        assert result.peak_position == 50.0
        assert result.peak_position_error is None
        assert result.peak_amplitude == pytest.approx(10.0, rel=0.02)

    def test_everything_fixed(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(
            x, y, "Gaussian",
            {"baseline_type": "None",
             "fixed_parameters": {"amplitude": 13.0, "center": 50.0, "fwhm": 6.0}})

        assert (result.peak_position, result.fwhm, result.peak_amplitude) == (50.0, 6.0, 13.0)

    def test_fixed_amplitude_sign_follows_the_dip(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, -8.0)], baseline=10.0, noise=0.05)

        result = fit_single_spectrum(
            x, y, "Gaussian",
            {"peak_direction": "both", "fixed_parameters": {"amplitude": -8.0}})

        assert result.peak_polarity == -1
        assert result.peak_amplitude == pytest.approx(-8.0)


class TestRejections:
    def test_signal_to_noise_requirement(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"minimum_peak_snr": 1e6})

        assert result.fit_status == "no_peak"
        assert "signal-to-noise" in result.error_message

    def test_minimum_width(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"minimum_fwhm": 10.0})

        assert result.fit_status == "no_peak"
        assert "below the configured minimum" in result.error_message

    def test_maximum_width(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"maximum_fwhm": 3.0})

        assert result.fit_status == "no_peak"
        assert "above the configured maximum" in result.error_message

    def test_peak_must_improve_on_the_baseline(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"minimum_model_improvement": 0.99999})

        assert result.fit_status == "no_peak"
        assert "improve" in result.error_message

    def test_rejected_fits_still_carry_the_fitted_curve(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"minimum_peak_snr": 1e6})

        assert np.isfinite(result.fitted_curve).any()

    def test_low_r_squared_is_a_status_not_a_rejection(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"minimum_r_squared": 0.99999})

        assert result.fit_status == "low_r_squared"
        assert "R squared" in result.error_message and "is below the minimum" in result.error_message
        assert result.peak_position == pytest.approx(50.0, abs=0.1)

    def test_low_signal_status(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"minimum_amplitude": 100.0})

        assert result.fit_status == "low_signal"


class TestFailures:
    def test_unsupported_model(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Cauchy")

        assert result.fit_status == "fit_failed"
        assert "Unsupported fitting model" in result.error_message

    def test_unknown_baseline(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"baseline_type": "cubic"})

        assert result.fit_status == "fit_failed"
        assert "Unknown baseline" in result.error_message

    @pytest.mark.parametrize("x, y, message", [
        (np.arange(8.0), np.arange(8.0), "nine"),
        (np.arange(10.0), np.arange(9.0), "same length"),
        (np.r_[np.arange(9.0), np.nan], np.arange(10.0), "X values"),
    ])
    def test_bad_arrays_are_reported_not_raised(self, x, y, message):
        result = fit_single_spectrum(x, y, "Gaussian")

        assert result.fit_status == "fit_failed"
        assert message in result.error_message

    def test_flat_spectrum(self):
        result = fit_single_spectrum(np.arange(100.0), np.full(100, 5.0), "Gaussian")

        assert result.fit_status == "fit_failed"

    def test_too_few_points_in_the_window(self, clean_peak):
        x, y = clean_peak

        result = fit_single_spectrum(x, y, "Gaussian", {"minimum_local_fit_points": 100000})

        assert result.fit_status == "fit_failed"
        assert "too few data points" in result.error_message

    def test_a_failed_result_has_no_numbers(self):
        result = fit_single_spectrum([1, 2, 3], [1, 2, 3], "Gaussian")

        assert result.peak_position is None
        assert result.fitted_curve is None

    def test_settings_are_not_modified(self, clean_peak):
        x, y = clean_peak
        settings = {"fixed_parameters": {"fwhm": 6.0}, "baseline_type": "Linear"}
        snapshot = {"fixed_parameters": {"fwhm": 6.0}, "baseline_type": "Linear"}

        fit_single_spectrum(x, y, "Gaussian", settings)

        assert settings == snapshot

    def test_inputs_are_not_modified(self, clean_peak):
        x, y = clean_peak
        x_copy, y_copy = x.copy(), y.copy()

        fit_single_spectrum(x, y, "Gaussian")

        assert np.array_equal(x, x_copy) and np.array_equal(y, y_copy)
