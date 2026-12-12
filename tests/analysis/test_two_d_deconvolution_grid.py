# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Whole-grid and single-pixel deconvolution fitting."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis import two_d_deconvolution as module
from spectramap.analysis.two_d_deconvolution import (
    DeconvolutionComponent as Component,
    DeconvolutionResultMap,
    fit_full_grid,
    fit_single_pixel_deconvolution,
    store_deconvolution_pixel_result,
)

AXIS = np.linspace(0.0, 100.0, 201)


def gaussian(axis, centre, height, width):
    return height * np.exp(-4.0 * np.log(2.0) * ((axis - centre) / width) ** 2)


def make_dataset(rows=2, columns=3, b_height=6.0, calibrated=False, status=None, flat=(), seed=0):
    rng = np.random.default_rng(seed)
    calibrated_axes = np.stack([
        np.stack([AXIS + 5.0 + 0.1 * (row * columns + column) for column in range(columns)]) for row in range(rows)])
    spectra = np.zeros((rows, columns, AXIS.size))
    for row in range(rows):
        for column in range(columns):
            axis = calibrated_axes[row, column] if calibrated else AXIS
            shift = 0.3 * column + 0.2 * row
            spectra[row, column] = (1.0 + gaussian(axis, 40.0 + shift, 10.0, 6.0) + gaussian(axis, 60.0 + shift, b_height, 8.0)
                                    + rng.normal(0.0, 0.02, AXIS.size))
    for row, column in flat:
        spectra[row, column] = 3.0
    dataset = SimpleNamespace(
        spectral_dataset=SimpleNamespace(metadata=SimpleNamespace(size_y=rows, size_x=columns), spectra=spectra, spectral_axis=AXIS),
        is_calibrated=calibrated, calibrated_dataset=None)
    if calibrated:
        dataset.calibrated_dataset = SimpleNamespace(
            calibrated_axes=calibrated_axes,
            calibration_map=None if status is None else SimpleNamespace(status=np.array(status, dtype=object)))
    return dataset


def components(a_centre=40.0):
    return [Component("A", "Gaussian", a_centre, 6.0, 10.0), Component("B", "Gaussian", 60.0, 8.0, 6.0)]


SETTINGS = {"detect_before_fit": False}


class TestFitFullGrid:
    def test_every_pixel_is_fitted_into_one_map_per_component(self):
        dataset, parts = make_dataset(), components()

        maps, labels = fit_full_grid(dataset, parts, fit_settings=SETTINGS)

        assert labels == ["A", "B"] and len(maps) == 2 and all(isinstance(m, DeconvolutionResultMap) for m in maps)
        for row in range(2):
            for column in range(3):
                shift = 0.3 * column + 0.2 * row
                assert maps[0].fit_status[row, column] == maps[1].fit_status[row, column] == "valid"
                assert maps[0].peak_position[row, column] == pytest.approx(40.0 + shift, abs=0.05)
                assert maps[1].peak_position[row, column] == pytest.approx(60.0 + shift, abs=0.1)
                assert maps[0].peak_amplitude[row, column] == pytest.approx(10.0, rel=0.02)
        assert (maps[0].fit_source == "deconvolution").all()

    def test_the_maps_describe_the_run(self):
        parts = components()

        maps, _ = fit_full_grid(make_dataset(), parts, 10.0, 90.0, "Quadratic", fit_settings={**SETTINGS, "component_labeling": "left_to_right"})

        for result_map in maps:
            assert result_map.components is parts and result_map.component_labels == ["A", "B"]
            assert (result_map.roi_minimum, result_map.roi_maximum) == (10.0, 90.0)
            assert result_map.baseline_mode == "Polynomial degree 2" and result_map.component_labeling == "left_to_right"
            assert result_map.is_quick_validation is False and result_map.validation_row_limit == 2
            assert result_map.validation_total_rows == 2

    def test_the_total_curve_array_is_shared_and_optional(self):
        maps, _ = fit_full_grid(make_dataset(), components(), fit_settings=SETTINGS)
        none, _ = fit_full_grid(make_dataset(), components(), fit_settings={**SETTINGS, "store_total_curves": False})

        assert maps[0].total_fitted_curves is maps[1].total_fitted_curves
        assert maps[0].total_fitted_curves.shape == (2, 3, 201) and np.isfinite(maps[0].total_fitted_curves).all()
        assert none[0].total_fitted_curves is None

    def test_progress_counts_every_pixel(self):
        progress = []

        fit_full_grid(make_dataset(), components(), fit_settings=SETTINGS, progress_callback=lambda d, t: progress.append((d, t)))

        assert progress == [(i, 6) for i in range(1, 7)]

    def test_cancelling_returns_what_has_been_fitted(self):
        answers = iter([False, False, True])

        maps, labels = fit_full_grid(make_dataset(), components(), fit_settings=SETTINGS, cancel_check=lambda: next(answers))

        assert maps[0].fit_status[0, 0] == maps[0].fit_status[0, 1] == "valid"
        assert maps[0].fit_status[0, 2] == "not_processed" and (maps[0].fit_status[1] == "not_processed").all()
        assert labels == ["A", "B"] and maps[0].screened_pixel_count == 2

    def test_a_quick_validation_covers_only_the_first_rows(self):
        progress = []

        maps, _ = fit_full_grid(make_dataset(rows=3), components(), fit_settings=SETTINGS, row_limit=2,
                                progress_callback=lambda d, t: progress.append((d, t)))

        assert progress[-1] == (6, 6)
        assert maps[0].is_quick_validation is True and maps[0].validation_row_limit == 2 and maps[0].validation_total_rows == 3
        assert (maps[0].fit_status[2] == "not_processed").all() and (maps[0].fit_status[:2] == "valid").all()

    @pytest.mark.parametrize("limit, rows_done, quick", [(10, 2, False), (2, 2, False), (0, 0, True), (-4, 0, True)])
    def test_row_limit_edge_cases(self, limit, rows_done, quick):
        maps, _ = fit_full_grid(make_dataset(), components(), fit_settings=SETTINGS, row_limit=limit)

        assert maps[0].is_quick_validation is quick and maps[0].validation_row_limit == rows_done
        assert (maps[0].fit_status == "valid").sum() == rows_done * 3

    def test_components_are_required(self):
        with pytest.raises(ValueError, match="Define at least one component"):
            fit_full_grid(make_dataset(), [], fit_settings=SETTINGS)

    def test_pixels_without_structure_are_not_fitted(self):
        maps, _ = fit_full_grid(make_dataset(flat=[(0, 1)]), components(), fit_settings=SETTINGS)

        assert all(m.fit_status[0, 1] == "no_peak" for m in maps)
        assert maps[0].error_message[0, 1] == "No significant spectral structure above noise."
        assert (maps[0].screened_pixel_count, maps[0].skipped_pixel_count) == (5, 1)
        assert maps[1].screened_pixel_count == 5

    def test_pixels_without_accepted_calibration_are_skipped(self):
        status = [["valid", "failed", "valid"], ["valid", "valid", "valid"]]

        maps, _ = fit_full_grid(make_dataset(calibrated=True, status=status), components(), fit_settings=SETTINGS)

        assert all(m.fit_status[0, 1] == "skipped" for m in maps)
        assert maps[0].error_message[0, 1] == "Calibration was not accepted for this pixel."
        assert maps[0].skipped_pixel_count == 1 and maps[0].fit_status[0, 0] == "valid"

    def test_each_pixel_is_fitted_on_its_own_calibrated_axis(self):
        maps, _ = fit_full_grid(make_dataset(calibrated=True), components(), fit_settings=SETTINGS)

        assert maps[0].peak_position[0, 0] == pytest.approx(40.0, abs=0.05)
        assert maps[0].peak_position[1, 2] == pytest.approx(40.0 + 0.3 * 2 + 0.2 * 1, abs=0.05)

    def test_a_calibrated_dataset_without_a_calibration_map_is_accepted(self):
        maps, _ = fit_full_grid(make_dataset(calibrated=True, status=None), components(), fit_settings=SETTINGS)

        assert (maps[0].fit_status == "valid").all()

    def test_a_failing_fit_is_recorded_and_the_run_continues(self, monkeypatch):
        original = module.fit_representative_spectrum

        def flaky(x, y, parts, **kwargs):
            if y[0] == 123.0:
                raise ValueError("boom")
            return original(x, y, parts, **kwargs)

        dataset = make_dataset()
        dataset.spectral_dataset.spectra[0, 1, 0] = 123.0
        monkeypatch.setattr(module, "fit_representative_spectrum", flaky)

        maps, _ = fit_full_grid(dataset, components(), fit_settings={**SETTINGS, "minimum_peak_snr": 1.0})

        assert all(m.fit_status[0, 1] == "failed" and m.error_message[0, 1] == "boom" for m in maps)
        assert maps[0].fit_status[0, 2] == "valid" and maps[0].fit_status[1, 0] == "valid"


class TestSeeding:
    @pytest.fixture
    def starts(self, monkeypatch):
        original = module.fit_representative_spectrum
        starts = []

        def recording(x, y, parts, **kwargs):
            if kwargs.get("reference_components") is not None and len(parts) == 2:
                starts.append((parts[0].center, parts[0].lower_center, parts[0].upper_center))
            return original(x, y, parts, **kwargs)

        monkeypatch.setattr(module, "fit_representative_spectrum", recording)
        return starts

    def test_each_pixel_starts_from_the_previous_fit_and_each_row_from_the_first_of_the_row_above(self, starts):
        fit_full_grid(make_dataset(rows=2, columns=2), components(38.0), fit_settings={**SETTINGS, "prune_insignificant_components": False})

        assert starts[0][0] == 38.0
        assert starts[1][0] == pytest.approx(40.0, abs=0.05)
        assert starts[2][0] == pytest.approx(40.0, abs=0.05)
        assert starts[3][0] == pytest.approx(40.2, abs=0.05)

    def test_a_failure_resets_the_seed(self, monkeypatch):
        original = module.fit_representative_spectrum
        centres = []

        def flaky(x, y, parts, **kwargs):
            centres.append(parts[0].center)
            if y[0] == 123.0:
                raise ValueError("boom")
            return original(x, y, parts, **kwargs)

        dataset = make_dataset(rows=1, columns=3)
        dataset.spectral_dataset.spectra[0, 1, 0] = 123.0
        monkeypatch.setattr(module, "fit_representative_spectrum", flaky)

        fit_full_grid(dataset, components(38.0), fit_settings={**SETTINGS, "prune_insignificant_components": False, "minimum_peak_snr": 1.0})

        assert centres[0] == 38.0 and centres[1] == pytest.approx(40.0, abs=0.05) and centres[2] == 38.0

    def test_the_fit_is_limited_to_the_representative_window_by_default(self, starts):
        fit_full_grid(make_dataset(rows=1, columns=1), components(), fit_settings={**SETTINGS, "prune_insignificant_components": False})

        assert starts[0][1:] == (34.0, 46.0)

    def test_the_window_constraint_can_be_switched_off_and_resized(self, starts):
        off = {**SETTINGS, "prune_insignificant_components": False, "constrain_to_representative_fit": False}
        wide = {**SETTINGS, "prune_insignificant_components": False, "center_window_fwhm": 2.0}

        fit_full_grid(make_dataset(rows=1, columns=1), components(), fit_settings=off)
        fit_full_grid(make_dataset(rows=1, columns=1), components(), fit_settings=wide)

        assert starts[0][1:] == (None, None) and starts[1][1:] == (28.0, 52.0)


class TestPruningInTheGrid:
    def test_a_component_without_signal_is_removed_and_explained(self):
        dataset = make_dataset(rows=1, columns=2, b_height=0.0)

        maps, _ = fit_full_grid(dataset, components(), fit_settings=SETTINGS)

        assert (maps[0].fit_status == "valid").all()
        assert (maps[1].fit_status == "no_peak").all()
        assert "not statistically significant" in maps[1].error_message[0, 0] and np.isnan(maps[1].peak_position[0, 0])
        assert maps[0].peak_position[0, 0] == pytest.approx(40.0, abs=0.05)

    def test_pruning_can_be_switched_off(self):
        dataset = make_dataset(rows=1, columns=2, b_height=0.0)

        maps, _ = fit_full_grid(dataset, components(), fit_settings={**SETTINGS, "prune_insignificant_components": False})

        assert (maps[1].fit_status == "valid").all()

    def test_a_high_threshold_is_respected(self):
        maps, _ = fit_full_grid(make_dataset(rows=1, columns=1), components(), fit_settings={**SETTINGS, "component_minimum_delta_bic": 1e9})

        assert maps[0].fit_status[0, 0] == "valid" and maps[1].fit_status[0, 0] == "no_peak"


class TestDetectionStep:
    @pytest.fixture
    def evidence(self, monkeypatch):
        state = SimpleNamespace(kwargs={}, spectra=None)
        shape = (2, 3)
        state.result = {
            "p_value": np.full(shape, 0.001), "q_value": np.full(shape, 0.01), "t_score": np.full(shape, 8.0),
            "reason": np.full(shape, "", dtype=object)}

        def fake(spectra, **kwargs):
            state.spectra, state.kwargs = spectra, kwargs
            return state.result

        monkeypatch.setattr(module, "evaluate_map_evidence", fake)
        monkeypatch.setattr(module, "screen_pixel_for_deconvolution", lambda *a, **k: pytest.fail("simple screen used"))
        return state

    def test_significant_pixels_are_fitted_and_carry_their_scores(self, evidence):
        maps, _ = fit_full_grid(make_dataset(), components(), 10.0, 90.0, "Linear", fit_settings={})

        assert (maps[0].fit_status == "valid").all() and (maps[0].detection_p_value == 0.001).all()
        assert (maps[1].detection_score == 8.0).all()
        kwargs = evidence.kwargs
        assert evidence.spectra.shape == (2, 3, 201) and kwargs["spectral_axis"].shape == (201,)
        assert (kwargs["roi_minimum"], kwargs["roi_maximum"], kwargs["baseline_type"]) == (10.0, 90.0, "Linear")
        assert kwargs["calibrated_axes"] is None and kwargs["valid_mask"] is None and kwargs["peak_direction"] == "Positive only"

    def test_the_direction_follows_the_components_or_the_setting(self, evidence):
        dips = [Component("A", "Gaussian", 40.0, 6.0, -10.0)]

        fit_full_grid(make_dataset(rows=1, columns=1), dips, fit_settings={"prune_insignificant_components": False})
        assert evidence.kwargs["peak_direction"] == "Negative only"

        fit_full_grid(make_dataset(rows=1, columns=1), dips, fit_settings={"peak_direction": "Positive and negative"})
        assert evidence.kwargs["peak_direction"] == "Positive and negative"

    def test_pixels_that_are_not_significant_are_not_fitted(self, evidence):
        evidence.result["q_value"] = np.array([[0.01, 0.5, 0.01], [np.nan, 0.10001, 0.1]])
        evidence.result["p_value"] = np.array([[0.001, 0.04, 0.001], [0.9995, 0.2, 0.001]])
        evidence.result["reason"][1, 1] = ""
        evidence.result["reason"][1, 0] = ""

        maps, _ = fit_full_grid(make_dataset(), components(), fit_settings={})

        statuses = maps[0].fit_status
        assert statuses[0, 0] == statuses[0, 2] == statuses[1, 2] == "valid"
        assert statuses[0, 1] == statuses[1, 0] == statuses[1, 1] == "no_peak"
        assert maps[0].error_message[0, 1] == "No statistically significant peak in the ROI (p = 0.04)."
        assert maps[0].error_message[1, 0] == "No statistically significant peak in the ROI (no peak-shaped feature found)."
        assert maps[0].skipped_pixel_count == 3 and maps[0].screened_pixel_count == 3
        assert maps[1].detection_p_value[0, 1] == 0.04

    def test_a_supplied_reason_is_used_and_the_threshold_can_change(self, evidence):
        evidence.result["q_value"][0, 0] = 0.2
        evidence.result["reason"][0, 0] = "calibration problem"

        maps, _ = fit_full_grid(make_dataset(), components(), fit_settings={})
        relaxed, _ = fit_full_grid(make_dataset(), components(), fit_settings={"detection_fdr_floor": 0.25})

        assert maps[0].error_message[0, 0] == "calibration problem" and relaxed[0].fit_status[0, 0] == "valid"

    def test_the_calibration_status_masks_the_detection_and_the_axes_are_passed_on(self, evidence):
        status = [["valid", "failed", "valid"], ["valid", "valid", "valid"]]

        fit_full_grid(make_dataset(calibrated=True, status=status), components(), fit_settings={})

        assert evidence.kwargs["valid_mask"].tolist() == [[True, False, True], [True, True, True]]
        assert evidence.kwargs["calibrated_axes"].shape == (2, 3, 201)


class TestSinglePixel:
    def test_a_pixel_is_fitted_with_the_given_components(self):
        fit = fit_single_pixel_deconvolution(make_dataset(), components(), 1, 2)

        assert [c.center for c in fit.components] == pytest.approx([40.8, 60.8], abs=0.1)
        assert fit.r_squared > 0.999 and not hasattr(fit, "kept_indices")

    @pytest.mark.parametrize("row, column", [(-1, 0), (0, -1), (2, 0), (0, 3)])
    def test_pixels_outside_the_map(self, row, column):
        with pytest.raises(ValueError, match="outside the dataset"):
            fit_single_pixel_deconvolution(make_dataset(), components(), row, column)

    def test_the_calibrated_axis_is_used(self):
        fit = fit_single_pixel_deconvolution(make_dataset(calibrated=True), components(), 0, 0)

        assert fit.components[0].center == pytest.approx(40.0, abs=0.05) and fit.x[0] == pytest.approx(5.0)

    def test_the_fitting_range_baseline_and_settings_are_passed_on(self):
        fit = fit_single_pixel_deconvolution(make_dataset(), components(), 0, 0, 20.0, 80.0, "Linear")

        assert fit.x.min() >= 20.0 and fit.x.max() <= 80.0

        with pytest.raises(ValueError, match="Representative fit failed"):
            fit_single_pixel_deconvolution(make_dataset(), components(), 0, 0, fit_settings={"maximum_fev": 1})

    def test_pruning_reports_the_kept_and_dropped_components(self):
        dataset = make_dataset(b_height=0.0)

        fit = fit_single_pixel_deconvolution(dataset, components(), 0, 0, prune_components=True)

        assert fit.kept_indices == [0] and list(fit.dropped_components) == [1] and len(fit.components) == 1

    def test_pruning_keeps_real_components_and_a_single_component_is_untouched(self):
        both = fit_single_pixel_deconvolution(make_dataset(), components(), 0, 0, prune_components=True)
        single = fit_single_pixel_deconvolution(make_dataset(), components()[:1], 0, 0, prune_components=True)

        assert both.kept_indices == [0, 1] and both.dropped_components == {}
        assert not hasattr(single, "kept_indices")

    def test_the_representative_window_applies_only_when_pruning(self, monkeypatch):
        seen, firsts = [], []
        original = module.fit_representative_spectrum
        monkeypatch.setattr(module, "fit_representative_spectrum",
                            lambda x, y, parts, **kw: seen.append(parts[0].lower_center) or original(x, y, parts, **kw))

        for settings, prune in [(None, False), (None, True), ({"constrain_to_representative_fit": False}, True)]:
            seen.clear()
            fit_single_pixel_deconvolution(make_dataset(), components(), 0, 0, fit_settings=settings, prune_components=prune)
            firsts.append(seen[0])

        assert firsts == [None, 34.0, None]


class TestStoreSinglePixel:
    def maps(self, count=2):
        return [DeconvolutionResultMap((2, 3), 201) for _ in range(count)]

    def test_a_pruned_fit_is_stored_with_its_kept_and_dropped_components(self):
        dataset, parts, maps = make_dataset(b_height=0.0), components(), self.maps()
        fit = fit_single_pixel_deconvolution(dataset, parts, 0, 1, prune_components=True)

        store_deconvolution_pixel_result(fit, parts, maps, 0, 1, AXIS)

        assert maps[0].fit_status[0, 1] == "valid" and maps[0].fit_source[0, 1] == "manual"
        assert maps[1].fit_status[0, 1] == "no_peak" and "not statistically significant" in maps[1].error_message[0, 1]

    def test_an_unpruned_fit_is_stored_component_by_component(self):
        parts, maps = components(), self.maps()
        fit = fit_single_pixel_deconvolution(make_dataset(), parts, 0, 0)

        store_deconvolution_pixel_result(fit, parts, maps, 1, 2, AXIS)

        assert maps[0].peak_position[1, 2] == pytest.approx(40.0, abs=0.1) and maps[1].peak_position[1, 2] == pytest.approx(60.0, abs=0.1)
        assert np.isnan(maps[0].peak_position[0, 0])

    def test_explicit_indices_override_the_ones_on_the_fit(self):
        parts, maps = components(), self.maps(3)
        fit = fit_single_pixel_deconvolution(make_dataset(), parts, 0, 0)

        store_deconvolution_pixel_result(fit, parts, maps, 0, 0, AXIS, component_indices=[0, 2], dropped_components={1: 2.0})

        assert maps[2].peak_position[0, 0] == pytest.approx(60.0, abs=0.1)
        assert maps[1].fit_status[0, 0] == "no_peak" and "2.0" in maps[1].error_message[0, 0]
