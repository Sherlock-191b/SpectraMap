# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Whole-map fitting drivers: storing results, per-pixel calibration and target-peak fitting."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis import fit_worker as module
from spectramap.analysis.fit_worker import (
    _fit_one_pixel,
    _finite_or_nan,
    _is_pixel_calibration_valid,
    _print_fit_summary,
    _record_status,
    _safe_error_message,
    _score_map_detection,
    create_empty_fit_result_map,
    fit_dataset,
    fit_dataset_for_peaks,
    get_pixel_spectral_axis,
    is_cancelled,
    report_progress,
    store_single_result,
)

MAIN_FIELDS = [
    "peak_position", "peak_amplitude", "peak_intensity", "fwhm", "peak_area", "fit_residual",
    "r_squared", "baseline", "baseline_slope", "baseline_curvature", "detected_peak_position",
    "initial_fwhm", "fit_minimum", "fit_maximum",
]
EXTRA_FIELDS = [
    "peak_position_error", "peak_amplitude_error", "fwhm_error", "peak_area_error",
    "mixing", "mixing_error", "peak_polarity",
]


def outcome(status="valid", **values):
    """A stand-in for SingleFitResult carrying every attribute the storage code reads."""
    fields = {name: None for name in MAIN_FIELDS + EXTRA_FIELDS}
    fields.update(fit_status=status, error_message=None, fit_source="automatic", fitted_curve=None)
    fields.update(values)
    return SimpleNamespace(**fields)


def make_dataset(rows=2, columns=3, points=20, calibrated=False, calibration_status=None):
    spectra = np.zeros((rows, columns, points))
    for row in range(rows):
        for column in range(columns):
            spectra[row, column] = row * 10 + column
    dataset = SimpleNamespace(
        metadata=SimpleNamespace(size_y=rows, size_x=columns, pixel_count=rows * columns),
        spectra=spectra, spectral_axis=np.linspace(0.0, 1.0, points))
    if calibrated:
        dataset.calibrated_axes = np.stack([
            np.stack([np.linspace(0.0, 1.0, points) + 100.0 * (row + 1) + column for column in range(columns)])
            for row in range(rows)])
    if calibration_status is not None:
        dataset.calibration_map = SimpleNamespace(status=np.array(calibration_status, dtype=object))
    return dataset


def pixel_id(spectrum):
    return int(spectrum[0])


@pytest.fixture
def fitter(monkeypatch):
    """Replace the single-spectrum fitter; outcomes are chosen per pixel id (row * 10 + column)."""
    state = SimpleNamespace(calls=[], by_pixel={}, default=lambda settings: outcome(
        peak_position=100.0, peak_amplitude=5.0, fwhm=10.0, r_squared=0.99))

    def fake(axis, spectrum, model, settings):
        state.calls.append(SimpleNamespace(axis=axis, pixel=pixel_id(spectrum), model=model, settings=settings))
        chooser = state.by_pixel.get(pixel_id(spectrum), state.default)
        return chooser(settings)

    monkeypatch.setattr(module, "fit_single_spectrum", fake)
    return state


class TestEmptyResultMap:
    def test_shapes_and_initial_values(self):
        result_map = create_empty_fit_result_map(SimpleNamespace(size_y=2, size_x=3))

        for name in MAIN_FIELDS:
            array = getattr(result_map, name)
            assert array.shape == (2, 3) and array.dtype == np.float32 and np.isnan(array).all(), name
        for name in EXTRA_FIELDS + ["detection_p_value", "detection_score"]:
            array = getattr(result_map, name)
            assert array.shape == (2, 3) and array.dtype == np.float64 and np.isnan(array).all(), name
        assert (result_map.fit_status == "fit_failed").all()
        assert (result_map.fit_source == "automatic").all() and (result_map.error_message == "").all()
        assert result_map.fitted_curves is None

    def test_fitted_curves_are_allocated_on_request(self):
        result_map = create_empty_fit_result_map(SimpleNamespace(size_y=2, size_x=3), 50)

        assert result_map.fitted_curves.shape == (2, 3, 50)
        assert result_map.fitted_curves.dtype == np.float32 and np.isnan(result_map.fitted_curves).all()


class TestSmallHelpers:
    @pytest.mark.parametrize("value, expected", [("3.5", 3.5), (2, 2.0), (np.float32(1.5), 1.5)])
    def test_numbers_are_converted(self, value, expected):
        assert _finite_or_nan(value) == expected

    @pytest.mark.parametrize("value", [None, "abc", np.nan, np.inf, -np.inf, [1, 2], object()])
    def test_everything_else_becomes_nan(self, value):
        assert np.isnan(_finite_or_nan(value))

    def test_error_messages_are_made_single_line(self):
        assert _safe_error_message(None) == ""
        assert _safe_error_message("  first\r\nsecond\nthird  ") == "first  second third"
        assert _safe_error_message(ValueError("bad")) == "bad"

    def test_progress_and_cancellation_helpers(self):
        seen = []

        report_progress(3, 10, lambda done, total: seen.append((done, total)))
        report_progress(3, 10, None)

        assert seen == [(3, 10)]
        assert is_cancelled(None) is False and is_cancelled(lambda: True) is True
        assert is_cancelled(lambda: 0) is False


class TestStoreSingleResult:
    @pytest.fixture
    def result_map(self):
        return create_empty_fit_result_map(SimpleNamespace(size_y=2, size_x=3), 5)

    def full_outcome(self, **overrides):
        values = {name: float(index + 1) for index, name in enumerate(MAIN_FIELDS)}
        values.update({name: 0.5 * (index + 1) for index, name in enumerate(EXTRA_FIELDS)})
        values.update(error_message="line one\nline two", fitted_curve=np.arange(5.0))
        values.update(overrides)
        return outcome("valid", **values)

    def test_every_field_lands_in_the_right_pixel(self, result_map):
        store_single_result(self.full_outcome(), 1, 2, result_map)

        for index, name in enumerate(MAIN_FIELDS):
            assert getattr(result_map, name)[1, 2] == pytest.approx(index + 1), name
            assert np.isnan(getattr(result_map, name)[0, 0]), name
        for index, name in enumerate(EXTRA_FIELDS):
            assert getattr(result_map, name)[1, 2] == pytest.approx(0.5 * (index + 1)), name
        assert result_map.fit_status[1, 2] == "valid" and result_map.fit_status[0, 0] == "fit_failed"
        assert result_map.error_message[1, 2] == "line one line two"
        assert result_map.fitted_curves[1, 2].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]

    def test_missing_and_non_finite_values_are_stored_as_nan(self, result_map):
        store_single_result(self.full_outcome(peak_position=None, fwhm=np.inf, r_squared="n/a"), 0, 0, result_map)

        assert np.isnan(result_map.peak_position[0, 0]) and np.isnan(result_map.fwhm[0, 0])
        assert np.isnan(result_map.r_squared[0, 0])

    def test_a_curve_of_the_wrong_length_is_ignored(self, result_map):
        store_single_result(self.full_outcome(fitted_curve=np.arange(4.0)), 0, 0, result_map)

        assert np.isnan(result_map.fitted_curves[0, 0]).all()

    def test_no_curve_leaves_the_stored_one_alone(self, result_map):
        store_single_result(self.full_outcome(), 0, 0, result_map)
        store_single_result(self.full_outcome(fitted_curve=None), 0, 0, result_map)

        assert result_map.fitted_curves[0, 0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]

    def test_curves_are_skipped_when_the_map_does_not_keep_them(self):
        result_map = create_empty_fit_result_map(SimpleNamespace(size_y=1, size_x=1))

        store_single_result(self.full_outcome(), 0, 0, result_map)

        assert result_map.fitted_curves is None

    def test_the_source_is_stored_as_text_with_a_default(self, result_map):
        store_single_result(self.full_outcome(fit_source="batch_refit"), 0, 0, result_map)
        no_source = self.full_outcome()
        del no_source.fit_source
        store_single_result(no_source, 0, 1, result_map)

        assert result_map.fit_source[0, 0] == "batch_refit" and result_map.fit_source[0, 1] == "automatic"

    def test_a_manual_or_refit_valid_pixel_counts_as_detected(self, result_map):
        result_map.detection_p_value[:] = 0.7

        store_single_result(self.full_outcome(fit_source="user_refit"), 0, 0, result_map)
        store_single_result(self.full_outcome(fit_source="user_refit", fit_status="low_signal"), 0, 1, result_map)
        store_single_result(self.full_outcome(), 0, 2, result_map)

        assert result_map.detection_p_value[0, 0] == 0.0
        assert result_map.detection_p_value[0, 1] == 0.7 and result_map.detection_p_value[0, 2] == 0.7

    def test_the_map_is_returned(self, result_map):
        assert store_single_result(self.full_outcome(), 0, 0, result_map) is result_map

    def test_a_map_without_the_optional_arrays_is_tolerated(self, result_map):
        result_map.error_message = None
        result_map.fit_source = None
        result_map.detection_p_value = None
        result_map.mixing = None

        store_single_result(self.full_outcome(fit_source="user_refit"), 0, 0, result_map)


class TestPixelAxisAndCalibration:
    def test_the_raw_axis_without_calibration(self):
        dataset = make_dataset()

        assert get_pixel_spectral_axis(dataset, 1, 2).tolist() == dataset.spectral_axis.tolist()

    def test_the_calibrated_axis_is_per_pixel(self):
        dataset = make_dataset(calibrated=True)

        assert get_pixel_spectral_axis(dataset, 1, 2)[0] == 202.0
        assert get_pixel_spectral_axis(dataset, 0, 0)[0] == 100.0

    def test_calibration_validity(self):
        status = [["valid", "failed", "valid"], ["valid", "valid", "failed"]]
        dataset = make_dataset(calibration_status=status)

        assert _is_pixel_calibration_valid(dataset, 0, 0) is True
        assert _is_pixel_calibration_valid(dataset, 0, 1) is False
        assert _is_pixel_calibration_valid(make_dataset(), 0, 1) is True

    def test_a_broken_calibration_map_counts_as_invalid(self):
        dataset = make_dataset()
        dataset.calibration_map = SimpleNamespace(status=np.array([["valid"]], dtype=object))
        assert _is_pixel_calibration_valid(dataset, 1, 1) is False

        dataset.calibration_map = SimpleNamespace(status=None)
        assert _is_pixel_calibration_valid(dataset, 0, 0) is False


class TestFitOnePixel:
    def test_the_pixels_own_axis_and_spectrum_are_fitted(self, fitter):
        dataset = make_dataset(calibrated=True)

        _fit_one_pixel(dataset, 1, 2, "Gaussian", {"a": 1})

        call = fitter.calls[0]
        assert call.pixel == 12 and call.axis[0] == 202.0 and call.model == "Gaussian"
        assert call.settings == {"a": 1}

    def test_the_callers_settings_are_not_shared(self, fitter):
        settings = {"a": 1}

        _fit_one_pixel(make_dataset(), 0, 0, "Gaussian", settings)
        fitter.calls[0].settings["changed"] = True

        assert settings == {"a": 1}

    def test_an_unaccepted_calibration_skips_the_fit_when_required(self, fitter):
        dataset = make_dataset(calibration_status=[["failed"] * 3, ["valid"] * 3])

        result = _fit_one_pixel(dataset, 0, 1, "Gaussian", {"require_valid_calibration": True})

        assert result.fit_status == "calibration_unavailable"
        assert result.error_message == "Calibration was not accepted for this pixel."
        assert result.fit_source == "automatic" and fitter.calls == []

    def test_calibration_is_ignored_unless_required(self, fitter):
        dataset = make_dataset(calibration_status=[["failed"] * 3, ["valid"] * 3])

        _fit_one_pixel(dataset, 0, 1, "Gaussian", {})

        assert len(fitter.calls) == 1

    def test_a_valid_calibration_allows_the_fit(self, fitter):
        dataset = make_dataset(calibration_status=[["valid"] * 3, ["valid"] * 3])

        _fit_one_pixel(dataset, 0, 1, "Gaussian", {"require_valid_calibration": True})

        assert len(fitter.calls) == 1


class TestStatusRecording:
    def test_counts_and_the_first_example_per_status(self):
        counts, examples = {}, {}

        for status, message in [("failed", "first"), ("failed", "second"), ("valid", ""), ("valid", "late"),
                                ("no_peak", None)]:
            _record_status(outcome(status, error_message=message), counts, examples)

        assert counts == {"failed": 2, "valid": 2, "no_peak": 1}
        assert examples == {"failed": "first", "valid": "late"}

    def test_the_summary_lists_statuses_alphabetically(self, capsys):
        _print_fit_summary("TITLE", {"valid": 3, "failed": 1}, {"failed": "why"})

        lines = capsys.readouterr().out.splitlines()

        assert "TITLE" in lines
        assert lines.index("failed: 1") < lines.index("valid: 3")
        assert "failed: why" in lines


class TestFitDataset:
    def test_every_pixel_is_fitted_and_stored(self, fitter):
        fitter.by_pixel[11] = lambda s: outcome("fit_failed", error_message="window too small")

        result_map = fit_dataset(make_dataset(), "Gaussian")

        assert [call.pixel for call in fitter.calls] == [0, 1, 2, 10, 11, 12]
        assert result_map.peak_position[0, 0] == 100.0 and result_map.fit_status[0, 0] == "valid"
        assert result_map.fit_status[1, 1] == "fit_failed" and result_map.error_message[1, 1] == "window too small"
        assert np.isnan(result_map.peak_position[1, 1])

    def test_progress_is_reported_after_each_pixel(self, fitter):
        progress = []

        fit_dataset(make_dataset(), "Gaussian", progress_callback=lambda d, t: progress.append((d, t)))

        assert progress == [(i, 6) for i in range(1, 7)]

    def test_cancelling_returns_the_partial_map(self, fitter):
        answers = iter([False, False, True])

        result_map = fit_dataset(make_dataset(), "Gaussian", cancel_callback=lambda: next(answers))

        assert len(fitter.calls) == 2
        assert result_map.fit_status[0, 1] == "valid" and result_map.fit_status[0, 2] == "fit_failed"

    def test_fitted_curves_are_only_requested_and_kept_when_asked_for(self, fitter):
        fitter.default = lambda settings: outcome(peak_position=1.0, fitted_curve=np.ones(20))

        without = fit_dataset(make_dataset(), "Gaussian")
        with_curves = fit_dataset(make_dataset(), "Gaussian", {"store_fitted_curves": True})

        assert without.fitted_curves is None and fitter.calls[0].settings["return_fitted_curve"] is False
        assert with_curves.fitted_curves.shape == (2, 3, 20) and fitter.calls[-1].settings["return_fitted_curve"] is True
        assert with_curves.fitted_curves[1, 2].tolist() == [1.0] * 20

    def test_pixels_without_accepted_calibration_are_reported(self, fitter):
        dataset = make_dataset(calibration_status=[["valid", "failed", "valid"], ["valid"] * 3])

        result_map = fit_dataset(dataset, "Gaussian", {"require_valid_calibration": True})

        assert result_map.fit_status[0, 1] == "calibration_unavailable"
        assert len(fitter.calls) == 5

    def test_a_summary_is_printed(self, fitter, capsys):
        fit_dataset(make_dataset(), "Gaussian")

        assert "FIT STATUS SUMMARY" in capsys.readouterr().out


class TestScoreMapDetection:
    @pytest.fixture
    def captured(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(module, "evaluate_map_evidence", lambda spectra, **kwargs: seen.update(kwargs, spectra=spectra) or "scores")
        return seen

    def test_defaults(self, captured):
        dataset = make_dataset(calibrated=True)

        assert _score_map_detection(dataset, {}) == "scores"

        assert captured["spectra"].shape == (2, 3, 20)
        assert captured["baseline_type"] == "Constant" and captured["peak_direction"] == "Positive only"
        assert captured["roi_minimum"] is None and captured["valid_mask"] is None
        assert captured["calibrated_axes"] is dataset.calibrated_axes
        assert captured["spectral_axis"] is dataset.spectral_axis

    def test_settings_are_forwarded(self, captured):
        _score_map_detection(make_dataset(), {
            "roi_minimum": 1.0, "roi_maximum": 2.0, "baseline_type": "Linear", "peak_direction": "Negative only"})

        assert (captured["roi_minimum"], captured["roi_maximum"]) == (1.0, 2.0)
        assert captured["baseline_type"] == "Linear" and captured["peak_direction"] == "Negative only"
        assert captured["calibrated_axes"] is None

    def test_pixels_without_accepted_calibration_are_masked_out(self, captured):
        dataset = make_dataset(calibration_status=[["valid", "failed", "valid"], ["valid"] * 3])

        _score_map_detection(dataset, {"require_valid_calibration": True})

        assert captured["valid_mask"].tolist() == [[True, False, True], [True, True, True]]


def detection(p=None, q=None, reason=None, sign=None):
    shape = (2, 3)
    return {
        "p_value": np.full(shape, 0.001) if p is None else np.array(p, dtype=float),
        "q_value": np.full(shape, 0.01) if q is None else np.array(q, dtype=float),
        "t_score": np.full(shape, 9.0),
        "reason": np.full(shape, "", dtype=object) if reason is None else np.array(reason, dtype=object),
        "peak_sign": np.ones(shape, dtype=int) if sign is None else np.array(sign),
    }


class TestFitDatasetForPeaks:
    def run(self, dataset=None, positions=(100.0,), settings=None, **kwargs):
        return fit_dataset_for_peaks(
            dataset or make_dataset(), "Gaussian", list(positions), {"detect_before_fit": False, **(settings or {})}, **kwargs)

    def test_at_least_one_peak_is_needed(self):
        with pytest.raises(ValueError, match="At least one approved peak"):
            fit_dataset_for_peaks(make_dataset(), "Gaussian", [])

    def test_one_map_per_peak_with_the_target_in_the_settings(self, fitter):
        maps = self.run(positions=(100.0, 150.0))

        assert len(maps) == 2 and maps[0] is not maps[1]
        first, second = fitter.calls[0].settings, fitter.calls[1].settings
        assert first["target_peak_position"] == first["initial_peak_position"] == 100.0
        assert second["target_peak_position"] == second["initial_peak_position"] == 150.0
        assert first["skip_automatic_peak_detection"] is True
        assert [call.pixel for call in fitter.calls[:2]] == [0, 0]

    def test_progress_counts_pixels_times_peaks(self, fitter):
        progress = []

        self.run(positions=(100.0, 150.0), progress_callback=lambda d, t: progress.append((d, t)))

        assert progress[-1] == (12, 12) and len(progress) == 12

    def test_curves_are_allocated_per_map_when_requested(self, fitter):
        maps = self.run(positions=(100.0, 150.0), settings={"store_fitted_curves": True})

        assert all(m.fitted_curves.shape == (2, 3, 20) for m in maps)
        assert fitter.calls[0].settings["return_fitted_curve"] is True

    def test_cancelling_returns_the_maps_so_far(self, fitter):
        answers = iter([False, True])

        maps = self.run(cancel_callback=lambda: next(answers))

        assert len(fitter.calls) == 1 and maps[0].fit_status[0, 0] == "valid"

    def test_the_summary_is_printed(self, fitter, capsys):
        self.run()

        assert "TARGET FIT STATUS SUMMARY" in capsys.readouterr().out

    def test_without_the_detection_step_the_p_values_stay_empty(self, fitter):
        maps = self.run()

        assert np.isnan(maps[0].detection_p_value).all()


class TestDetectionGate:
    @pytest.fixture
    def gated(self, fitter, monkeypatch):
        scores = {"value": detection()}
        monkeypatch.setattr(module, "_score_map_detection", lambda dataset, settings: scores["value"])
        return scores

    def run(self, settings=None, **kwargs):
        return fit_dataset_for_peaks(make_dataset(), "Gaussian", [100.0], settings or {}, **kwargs)

    def test_significant_pixels_are_fitted_and_carry_their_scores(self, gated, fitter):
        maps = self.run()

        assert len(fitter.calls) == 6
        assert (maps[0].detection_p_value == 0.001).all() and (maps[0].detection_score == 9.0).all()

    def test_insignificant_pixels_are_not_fitted_and_become_no_peak(self, gated, fitter):
        gated["value"] = detection(q=[[0.01, 0.5, 0.01], [np.nan, 0.01, 0.10001]], p=[[0.001, 0.04, 0.001], [0.99, 0.001, 0.2]])

        maps = self.run()

        assert [call.pixel for call in fitter.calls] == [0, 2, 11]
        assert maps[0].fit_status[0, 1] == "no_peak" and maps[0].fit_status[1, 0] == "no_peak"
        assert maps[0].fit_status[1, 2] == "no_peak" and maps[0].fit_status[0, 0] == "valid"
        assert maps[0].detection_p_value[0, 1] == 0.04

    def test_the_no_peak_message_depends_on_the_p_value(self, gated, fitter):
        gated["value"] = detection(q=np.full((2, 3), 0.9), p=[[0.04, 0.9995, 0.5], [0.04, 0.04, 0.04]],
                                   reason=[["", "", "calibration was not accepted"], ["", "", ""]])

        maps = self.run()

        assert maps[0].error_message[0, 0] == "No statistically significant peak in the ROI (p = 0.04)."
        assert maps[0].error_message[0, 1] == "No statistically significant peak in the ROI (no peak-shaped feature found)."
        assert maps[0].error_message[0, 2] == "calibration was not accepted"

    def test_the_fdr_threshold_is_adjustable(self, gated, fitter):
        gated["value"] = detection(q=np.full((2, 3), 0.2))

        self.run()
        assert fitter.calls == []

        self.run({"detection_fdr_floor": 0.25})
        assert len(fitter.calls) == 6

    def test_progress_still_counts_rejected_pixels(self, gated, fitter):
        gated["value"] = detection(q=np.full((2, 3), 0.9))
        progress = []

        self.run(progress_callback=lambda d, t: progress.append((d, t)))

        assert progress[-1] == (6, 6)

    def test_the_detection_step_can_be_switched_off(self, fitter, monkeypatch):
        monkeypatch.setattr(module, "_score_map_detection", lambda *args: pytest.fail("should not be called"))

        fit_dataset_for_peaks(make_dataset(), "Gaussian", [100.0], {"detect_before_fit": False})

    def test_both_directions_follow_the_detected_sign(self, gated, fitter):
        gated["value"] = detection(sign=[[1, -1, 1], [-1, 1, 1]])

        self.run({"peak_direction": "Positive and negative"})

        directions = {call.pixel: call.settings["peak_direction"] for call in fitter.calls}
        assert directions[0] == "Positive only" and directions[1] == "Negative only" and directions[10] == "Negative only"

    def test_a_single_direction_is_left_alone(self, gated, fitter):
        gated["value"] = detection(sign=-np.ones((2, 3), dtype=int))

        self.run({"peak_direction": "Positive only"})

        assert all(call.settings["peak_direction"] == "Positive only" for call in fitter.calls)


class TestNeighbourSeeding:
    def seeded(self, fitter, outcomes):
        fitter.by_pixel.update(outcomes)
        return fit_dataset_for_peaks(
            make_dataset(), "Gaussian", [100.0], {"detect_before_fit": False, "fast_mode": True})

    @staticmethod
    def good(position, width):
        return lambda settings: outcome(peak_position=position, fwhm=width)

    def test_no_seeding_unless_fast_mode_is_on(self, fitter):
        fit_dataset_for_peaks(make_dataset(), "Gaussian", [100.0], {"detect_before_fit": False})

        assert all("initial_fwhm" not in call.settings for call in fitter.calls)
        assert all(call.settings["initial_peak_position"] == 100.0 for call in fitter.calls)

    def test_a_valid_pixel_seeds_the_next_one_in_the_row(self, fitter):
        self.seeded(fitter, {0: self.good(101.0, 9.0)})

        second = next(call for call in fitter.calls if call.pixel == 1)
        assert (second.settings["initial_peak_position"], second.settings["initial_fwhm"]) == (101.0, 9.0)
        assert "initial_fwhm" not in fitter.calls[0].settings

    def test_a_failed_seeded_fit_is_retried_without_the_seed(self, fitter):
        calls_for_one = []

        def flaky(settings):
            calls_for_one.append(dict(settings))
            return outcome("fit_failed") if "initial_fwhm" in settings else outcome(peak_position=100.0, fwhm=10.0)

        self.seeded(fitter, {0: self.good(101.0, 9.0), 1: flaky})

        assert len(calls_for_one) == 2
        assert "initial_fwhm" in calls_for_one[0] and calls_for_one[0]["initial_peak_position"] == 101.0
        assert "initial_fwhm" not in calls_for_one[1] and calls_for_one[1]["initial_peak_position"] == 100.0

    def test_a_failure_clears_the_seed(self, fitter):
        self.seeded(fitter, {0: self.good(101.0, 9.0), 1: lambda s: outcome("fit_failed")})

        third = next(call for call in fitter.calls if call.pixel == 2)
        assert "initial_fwhm" not in third.settings and third.settings["initial_peak_position"] == 100.0

    def test_a_new_row_starts_from_the_first_valid_pixel_of_the_previous_row(self, fitter):
        self.seeded(fitter, {0: lambda s: outcome("fit_failed"), 1: self.good(103.0, 8.0),
                             2: self.good(150.0, 20.0)})

        row_start = next(call for call in fitter.calls if call.pixel == 10)
        assert (row_start.settings["initial_peak_position"], row_start.settings["initial_fwhm"]) == (103.0, 8.0)

    def test_the_first_row_starts_without_a_seed(self, fitter):
        self.seeded(fitter, {})

        assert "initial_fwhm" not in fitter.calls[0].settings
