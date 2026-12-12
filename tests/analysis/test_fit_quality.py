# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Fit-quality checks: parameter validity, status, flags and reasons."""

import numpy as np
import pytest

from spectramap.analysis.fit_quality import (
    calculate_quality_flags,
    calculate_r_squared,
    calculate_rejection_reasons,
    calculate_residual,
    calculate_rmse,
    classify_fit_status,
    evaluate_fit_quality,
    validate_fit_parameters,
)


@pytest.fixture
def good():
    return {"peak_amplitude": 5.0, "peak_position": 100.0, "fwhm": 4.0, "peak_area": 21.0}


GOOD_METRICS = {"r_squared": 0.99}


class TestRmse:
    def test_known_value(self):
        assert calculate_rmse([3.0, 4.0]) == pytest.approx(np.sqrt(12.5))

    def test_zero_residual(self):
        assert calculate_rmse(np.zeros(10)) == 0.0

    def test_sign_does_not_matter(self):
        assert calculate_rmse([-2.0, 2.0]) == pytest.approx(2.0)


def test_statistics_helpers_are_re_exported():
    assert callable(calculate_residual)
    assert callable(calculate_r_squared)


class TestValidateFitParameters:
    def test_good_parameters(self, good):
        assert validate_fit_parameters(good)

    def test_short_names_are_accepted(self):
        assert validate_fit_parameters({"amplitude": 5.0, "center": 100.0, "fwhm": 4.0, "area": 21.0})

    @pytest.mark.parametrize("missing", ["peak_amplitude", "peak_position", "fwhm", "peak_area"])
    def test_every_value_is_required(self, good, missing):
        del good[missing]

        assert not validate_fit_parameters(good)

    def test_none_value(self, good):
        good["fwhm"] = None

        assert not validate_fit_parameters(good)

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_non_finite_values(self, good, bad):
        good["peak_position"] = bad

        assert not validate_fit_parameters(good)

    def test_zero_or_negative_width(self, good):
        for width in (0.0, -4.0):
            good["fwhm"] = width
            assert not validate_fit_parameters(good)

    def test_zero_amplitude(self, good):
        good.update(peak_amplitude=0.0, peak_area=0.0)

        assert not validate_fit_parameters(good)

    def test_area_must_have_the_amplitudes_sign(self, good):
        good["peak_area"] = -21.0

        assert not validate_fit_parameters(good)

    def test_dips_need_the_negative_direction(self, good):
        good.update(peak_amplitude=-5.0, peak_area=-21.0)

        assert not validate_fit_parameters(good)
        assert validate_fit_parameters(good, "Negative only")
        assert validate_fit_parameters(good, "Positive and negative")

    def test_peaks_are_rejected_in_negative_only_mode(self, good):
        assert not validate_fit_parameters(good, "Negative only")


class TestClassifyFitStatus:
    def test_good_fit(self, good):
        assert classify_fit_status(good, GOOD_METRICS) == "valid"

    def test_no_parameters(self):
        assert classify_fit_status(None, GOOD_METRICS) == "fit_failed"

    def test_unphysical_parameters(self, good):
        good["fwhm"] = -1.0

        assert classify_fit_status(good, GOOD_METRICS) == "invalid_parameters"

    def test_low_signal(self, good):
        status = classify_fit_status(good, GOOD_METRICS, {"minimum_amplitude": 10.0})

        assert status == "low_signal"

    def test_amplitude_exactly_at_the_minimum_is_fine(self, good):
        assert classify_fit_status(good, GOOD_METRICS, {"minimum_amplitude": 5.0}) == "valid"

    @pytest.mark.parametrize("metrics", [{}, {"r_squared": None}, {"r_squared": np.nan}])
    def test_missing_or_broken_r_squared(self, good, metrics):
        assert classify_fit_status(good, metrics) == "fit_failed"

    def test_default_minimum_r_squared(self, good):
        assert classify_fit_status(good, {"r_squared": 0.84}) == "low_r_squared"
        assert classify_fit_status(good, {"r_squared": 0.85}) == "valid"

    def test_custom_minimum_r_squared(self, good):
        status = classify_fit_status(good, {"r_squared": 0.9}, {"minimum_r_squared": 0.95})

        assert status == "low_r_squared"

    def test_invalid_parameters_win_over_low_signal(self, good):
        good["fwhm"] = -1.0

        status = classify_fit_status(good, GOOD_METRICS, {"minimum_amplitude": 10.0})

        assert status == "invalid_parameters"

    def test_low_signal_wins_over_low_r_squared(self, good):
        status = classify_fit_status(good, {"r_squared": 0.1}, {"minimum_amplitude": 10.0})

        assert status == "low_signal"

    def test_direction_setting_is_respected(self, good):
        good.update(peak_amplitude=-5.0, peak_area=-21.0)

        assert classify_fit_status(good, GOOD_METRICS) == "invalid_parameters"
        assert classify_fit_status(good, GOOD_METRICS, {"peak_direction": "Negative only"}) == "valid"


class TestQualityFlags:
    def test_good_fit_has_no_flags(self, good):
        assert calculate_quality_flags(good, GOOD_METRICS, local_noise=1.0) == []

    def test_no_parameters(self):
        assert calculate_quality_flags(None) == ["missing parameters"]

    def test_missing_values(self):
        flags = calculate_quality_flags({})

        assert "unstable amplitude" in flags
        assert "unstable center" in flags
        assert "unstable width" in flags

    def test_zero_amplitude(self, good):
        good["peak_amplitude"] = 0.0

        assert "zero amplitude" in calculate_quality_flags(good)

    def test_disallowed_direction(self, good):
        good["peak_amplitude"] = -5.0

        assert "peak direction not allowed" in calculate_quality_flags(good)

    def test_non_positive_width(self, good):
        good["fwhm"] = 0.0

        assert "non-positive width" in calculate_quality_flags(good)

    def test_width_limits(self, good):
        assert "unusual narrow width" in calculate_quality_flags(good, thresholds={"minimum_fwhm": 5.0})
        assert "unusual broad width" in calculate_quality_flags(good, thresholds={"maximum_fwhm": 3.0})
        assert calculate_quality_flags(good, thresholds={"minimum_fwhm": 4.0, "maximum_fwhm": 4.0}) == []

    def test_low_r_squared(self, good):
        assert "low R\u00b2" in calculate_quality_flags(good, {"r_squared": 0.5})

    def test_weak_signal_uses_the_noise_level(self, good):
        assert "weak signal" in calculate_quality_flags(good, local_noise=2.0)
        assert "weak signal" not in calculate_quality_flags(good, local_noise=1.0)

    def test_signal_to_noise_limit_is_adjustable(self, good):
        flags = calculate_quality_flags(good, thresholds={"minimum_peak_snr": 10.0}, local_noise=1.0)

        assert "weak signal" in flags

    def test_non_finite_noise_is_ignored(self, good):
        assert calculate_quality_flags(good, local_noise=np.nan) == []


class TestRejectionReasons:
    def test_good_fit_has_none(self, good):
        assert calculate_rejection_reasons(good, GOOD_METRICS) == []

    def test_no_parameters(self):
        assert calculate_rejection_reasons(None) == ["missing fitted parameters"]

    def test_unphysical_parameters(self, good):
        good["fwhm"] = -1.0

        reasons = calculate_rejection_reasons(good, GOOD_METRICS)

        assert "invalid or non-physical fitted parameters" in reasons

    def test_amplitude_below_minimum(self, good):
        reasons = calculate_rejection_reasons(good, GOOD_METRICS, {"minimum_amplitude": 10.0})

        assert "peak amplitude below minimum" in reasons

    def test_signal_to_noise(self, good):
        reasons = calculate_rejection_reasons(good, GOOD_METRICS, local_noise=2.0)

        assert "peak signal-to-noise below minimum" in reasons

    def test_width_limits(self, good):
        narrow = calculate_rejection_reasons(good, GOOD_METRICS, {"minimum_fwhm": 5.0})
        broad = calculate_rejection_reasons(good, GOOD_METRICS, {"maximum_fwhm": 3.0})

        assert "FWHM below configured minimum" in narrow
        assert "FWHM above configured maximum" in broad

    @pytest.mark.parametrize("metrics, text", [
        ({}, "missing R\u00b2"),
        ({"r_squared": np.nan}, "non-finite R\u00b2"),
        ({"r_squared": 0.5}, "R\u00b2 below configured minimum"),
    ])
    def test_r_squared_problems(self, good, metrics, text):
        assert text in calculate_rejection_reasons(good, metrics)

    def test_centre_moved_away_from_the_target(self, good):
        thresholds = {"maximum_target_shift": 2.0}

        far = calculate_rejection_reasons(good, GOOD_METRICS, thresholds, target_position=110.0)
        near = calculate_rejection_reasons(good, GOOD_METRICS, thresholds, target_position=101.0)

        assert "fitted center moved away from the selected target" in far
        assert near == []

    def test_target_shift_is_only_checked_when_a_limit_is_given(self, good):
        assert calculate_rejection_reasons(good, GOOD_METRICS, target_position=500.0) == []


class TestEvaluateFitQuality:
    def test_result_layout(self, good):
        result = evaluate_fit_quality(good, GOOD_METRICS)

        assert set(result) == {"status", "rejection_reasons", "quality_flags"}

    def test_good_fit(self, good):
        result = evaluate_fit_quality(good, GOOD_METRICS, local_noise=1.0)

        assert result == {"status": "valid", "rejection_reasons": [], "quality_flags": []}

    def test_a_poor_fit_of_a_real_peak_is_never_called_no_peak(self, good):
        result = evaluate_fit_quality(good, {"r_squared": 0.4})

        assert result["status"] == "low_r_squared"
        assert result["status"] != "no_peak"
        assert "R\u00b2 below configured minimum" in result["rejection_reasons"]
        assert "low R\u00b2" in result["quality_flags"]

    def test_failed_fit(self):
        result = evaluate_fit_quality(None)

        assert result["status"] == "fit_failed"
        assert result["rejection_reasons"] == ["missing fitted parameters"]
        assert result["quality_flags"] == ["missing parameters"]
