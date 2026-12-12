# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Batch recovery of flagged pixels (seeded and wider-window refits)."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis import batch_refit as module
from spectramap.analysis import fit_worker, two_d_deconvolution
from spectramap.analysis.batch_refit import (
    DEFAULT_REFIT_STATUSES,
    REVIEW_STATUSES,
    STATUS_DESCRIPTIONS,
    STRATEGIES,
    WEAK_PEAK_SOURCE,
    BatchRefitSummary,
    _passes_weak_rules,
    _pixel_axis_and_spectrum,
    _refit_deconvolution_pixel,
    _refit_standard_pixel,
    _weak_peak_settings,
    count_statuses,
    estimate_pixel_noise,
    find_flagged_pixels,
    global_seed,
    neighbor_seed,
    refit_flagged_pixels,
    refit_weak_peaks,
    restore_snapshot,
    snapshot_pixels,
)


def make_map(statuses, centers=None, widths=None, curve_points=0):
    status = np.array(statuses, dtype=object)
    shape = status.shape
    result = SimpleNamespace(
        fit_status=status,
        peak_position=np.full(shape, 100.0) if centers is None else np.array(centers, dtype=float),
        fwhm=np.full(shape, 10.0) if widths is None else np.array(widths, dtype=float),
        r_squared=np.full(shape, 0.99),
        fit_source=np.full(shape, "auto", dtype=object),
        error_message=np.full(shape, "", dtype=object),
        detection_p_value=np.full(shape, 0.5),
    )
    if curve_points:
        result.fitted_curves = np.zeros(shape + (curve_points,))
        result.total_fitted_curves = np.zeros(shape + (curve_points,))
    return result


def make_dataset(primary, fit_settings=None, calibrated=False, peak_result_maps=None, noise=1.0, seed=0):
    shape = primary.fit_status.shape
    axis = np.linspace(0.0, 200.0, 201)
    cube = np.random.default_rng(seed).normal(0.0, noise, shape + (axis.size,))
    spectral = SimpleNamespace(spectra=cube, spectral_axis=axis)
    calibrated_dataset = None
    if calibrated:
        calibrated_dataset = SimpleNamespace(
            calibrated_axes=np.stack([np.stack([axis + 1000.0 * (row + 1) + column for column in range(shape[1])])
                                      for row in range(shape[0])]))
    return SimpleNamespace(
        spectral_dataset=spectral, is_calibrated=calibrated, calibrated_dataset=calibrated_dataset,
        fit_settings=fit_settings, fit_model_name="Gaussian", fit_result_map=primary,
        peak_result_maps=peak_result_maps)


def good_result(**overrides):
    values = dict(fit_status="valid", peak_position=100.0, fwhm=10.0, peak_amplitude=50.0, fit_source="")
    values.update(overrides)
    return SimpleNamespace(**values)


GRID = [["valid"] * 5 for _ in range(5)]


class TestConstants:
    def test_the_default_statuses_are_a_subset_of_the_reviewable_ones(self):
        assert set(DEFAULT_REFIT_STATUSES) < set(REVIEW_STATUSES)
        assert "valid" not in REVIEW_STATUSES and "calibration_unavailable" not in REVIEW_STATUSES

    def test_no_peak_and_skipped_are_opt_in(self):
        assert not {"no_peak", "skipped"} & set(DEFAULT_REFIT_STATUSES)

    def test_every_reviewable_status_has_a_description(self):
        assert set(STATUS_DESCRIPTIONS) == set(REVIEW_STATUSES)

    def test_strategies(self):
        assert set(STRATEGIES) == {"neighbor", "relaxed", "both"}


class TestFlaggedPixels:
    STATUSES = [["valid", "failed", "no_peak"], ["low_r_squared", "valid", "failed"]]

    def test_counts(self):
        assert count_statuses(make_map(self.STATUSES)) == {"valid": 2, "failed": 2, "no_peak": 1, "low_r_squared": 1}

    def test_flagged_pixels_are_listed_in_row_major_order(self):
        found = find_flagged_pixels(make_map(self.STATUSES), ("failed", "low_r_squared"))

        assert found == [(0, 1), (1, 0), (1, 2)]

    def test_masked_pixels_are_left_out(self):
        masked = np.zeros((2, 3), bool)
        masked[0, 1] = True

        assert find_flagged_pixels(make_map(self.STATUSES), ("failed",), masked) == [(1, 2)]

    def test_a_mask_of_the_wrong_shape_is_ignored(self):
        assert find_flagged_pixels(make_map(self.STATUSES), ("failed",), np.ones((9, 9), bool)) == [(0, 1), (1, 2)]

    def test_nothing_flagged(self):
        assert find_flagged_pixels(make_map(self.STATUSES), ("skipped",)) == []


class TestSeeds:
    def grid(self):
        statuses = [["failed"] * 5 for _ in range(5)]
        centers = np.full((5, 5), np.nan)
        widths = np.full((5, 5), np.nan)
        return statuses, centers, widths

    def test_the_median_of_the_nearest_valid_neighbours(self):
        statuses, centers, widths = self.grid()
        statuses[2][3] = statuses[1][2] = "valid"
        centers[2, 3], widths[2, 3] = 100.0, 10.0
        centers[1, 2], widths[1, 2] = 110.0, 20.0

        assert neighbor_seed(make_map(statuses, centers, widths), 2, 2) == (105.0, 15.0)

    def test_the_closest_ring_wins(self):
        statuses, centers, widths = self.grid()
        statuses[2][3] = statuses[0][0] = "valid"
        centers[2, 3], widths[2, 3] = 100.0, 10.0
        centers[0, 0], widths[0, 0] = 500.0, 50.0

        assert neighbor_seed(make_map(statuses, centers, widths), 2, 2) == (100.0, 10.0)

    def test_the_search_widens_up_to_the_radius(self):
        statuses, centers, widths = self.grid()
        statuses[0][0] = "valid"
        centers[0, 0], widths[0, 0] = 500.0, 50.0
        fit_map = make_map(statuses, centers, widths)

        assert neighbor_seed(fit_map, 2, 2) == (500.0, 50.0)
        assert neighbor_seed(fit_map, 2, 2, radius=1) is None

    def test_unusable_neighbours_are_skipped_in_favour_of_the_next_ring(self):
        statuses, centers, widths = self.grid()
        statuses[2][3] = "valid"
        centers[2, 3], widths[2, 3] = 100.0, 0.0
        statuses[0][2] = "valid"
        centers[0, 2], widths[0, 2] = 120.0, 8.0

        assert neighbor_seed(make_map(statuses, centers, widths), 2, 2) == (120.0, 8.0)

    def test_no_valid_neighbour(self):
        assert neighbor_seed(make_map(self.grid()[0]), 2, 2) is None

    def test_the_global_seed_is_the_median_of_all_valid_pixels(self):
        fit_map = make_map([["valid", "valid", "failed"]], centers=[[100, 110, 999]], widths=[[10, 20, 500]])

        assert global_seed(fit_map) == (105.0, 15.0)

    def test_no_global_seed_without_usable_pixels(self):
        assert global_seed(make_map([["failed", "failed"]])) is None
        assert global_seed(make_map([["valid"]], centers=[[np.nan]])) is None
        assert global_seed(make_map([["valid"]], widths=[[0.0]])) is None


class TestSnapshots:
    def test_restoring_undoes_a_change(self):
        fit_map = make_map([["failed", "valid"]], curve_points=4)
        fit_map.fitted_curves[0, 0] = [1, 2, 3, 4]
        before = snapshot_pixels([fit_map], [(0, 0)])

        fit_map.fit_status[0, 0] = "valid"
        fit_map.peak_position[0, 0] = 555.0
        fit_map.fit_source[0, 0] = "batch_refit"
        fit_map.fitted_curves[0, 0] = 9.0
        fit_map.total_fitted_curves[0, 0] = 9.0
        restore_snapshot([fit_map], before)

        assert fit_map.fit_status[0, 0] == "failed" and fit_map.peak_position[0, 0] == 100.0
        assert fit_map.fit_source[0, 0] == "auto"
        assert fit_map.fitted_curves[0, 0].tolist() == [1, 2, 3, 4]
        assert fit_map.total_fitted_curves[0, 0].tolist() == [0, 0, 0, 0]

    def test_only_the_snapshotted_pixels_are_touched(self):
        fit_map = make_map([["failed", "failed"]])
        before = snapshot_pixels([fit_map], [(0, 0)])
        fit_map.peak_position[0] = [1.0, 2.0]

        restore_snapshot([fit_map], before)

        assert fit_map.peak_position[0].tolist() == [100.0, 2.0]

    def test_curves_are_copied_not_referenced(self):
        fit_map = make_map([["failed"]], curve_points=3)
        before = snapshot_pixels([fit_map], [(0, 0)])

        fit_map.fitted_curves[0, 0] = 7.0

        assert before[0][(0, 0)]["fitted_curve"].tolist() == [0.0, 0.0, 0.0]

    def test_missing_fields_are_recorded_as_none_and_ignored_on_restore(self):
        fit_map = make_map([["failed"]])
        before = snapshot_pixels([fit_map], [(0, 0)])

        assert before[0][(0, 0)]["fitted_curve"] is None and before[0][(0, 0)]["peak_area"] is None
        restore_snapshot([fit_map], before)

    def test_several_maps(self):
        maps = [make_map([["failed"]]), make_map([["failed"]])]
        before = snapshot_pixels(maps, [(0, 0)])
        maps[1].fwhm[0, 0] = 77.0

        restore_snapshot(maps, before)

        assert maps[1].fwhm[0, 0] == 10.0 and len(before) == 2


class TestPixelAxis:
    def test_the_raw_axis_is_used_when_not_calibrated(self):
        dataset = make_dataset(make_map([["valid", "valid"]]))

        axis, spectrum = _pixel_axis_and_spectrum(dataset, 0, 1)

        assert axis[0] == 0.0 and spectrum.shape == (201,)

    def test_the_calibrated_axis_is_per_pixel(self):
        dataset = make_dataset(make_map([["valid", "valid"]]), calibrated=True)

        assert _pixel_axis_and_spectrum(dataset, 0, 1)[0][0] == 1001.0

    def test_calibration_without_a_calibrated_dataset_falls_back(self):
        dataset = make_dataset(make_map([["valid"]]))
        dataset.is_calibrated = True

        assert _pixel_axis_and_spectrum(dataset, 0, 0)[0][0] == 0.0


class TestPixelNoise:
    def test_recovers_the_noise_level(self, rng):
        x = np.arange(3000.0)

        assert estimate_pixel_noise(x, rng.normal(0, 0.2, x.size)) == pytest.approx(0.2, rel=0.08)

    def test_a_peak_does_not_inflate_it(self, rng):
        x = np.linspace(0, 100, 3000)
        noise = rng.normal(0, 0.2, x.size)

        peak = 50.0 * np.exp(-0.5 * ((x - 50) / 5) ** 2)

        assert estimate_pixel_noise(x, peak + noise) == pytest.approx(estimate_pixel_noise(x, noise), rel=0.15)

    def test_the_roi_restricts_the_estimate(self, rng):
        x = np.arange(2000.0)
        y = np.where(x < 1000, rng.normal(0, 0.1, x.size), rng.normal(0, 5.0, x.size))

        assert estimate_pixel_noise(x, y, 0, 999) == pytest.approx(0.1, rel=0.15)
        assert estimate_pixel_noise(x, y, 999, 0) == pytest.approx(0.1, rel=0.15)
        assert estimate_pixel_noise(x, y, 1000, 1999) == pytest.approx(5.0, rel=0.15)

    def test_unsorted_and_non_finite_points(self, rng):
        x = np.arange(1000.0)
        y = rng.normal(0, 0.3, x.size)
        order = rng.permutation(x.size)
        y_bad = y.copy()
        y_bad[5] = np.nan

        assert estimate_pixel_noise(x[order], y[order]) == pytest.approx(estimate_pixel_noise(x, y))
        assert np.isfinite(estimate_pixel_noise(x, y_bad))

    def test_too_few_points(self):
        assert np.isnan(estimate_pixel_noise([1, 2, 3, 4], [1, 2, 3, 4]))
        assert np.isnan(estimate_pixel_noise(np.arange(100.0), np.arange(100.0), 10, 12))

    def test_a_smooth_ramp_has_no_noise(self):
        assert estimate_pixel_noise(np.arange(100.0), np.arange(100.0)) == 0.0


class TestStandardPixelRefit:
    @pytest.fixture
    def setup(self, monkeypatch):
        calls = SimpleNamespace(fits=[], stores=[], outcomes=[])

        def fake_fit(dataset, row, column, model, settings):
            calls.fits.append((dataset, row, column, model, settings))
            outcome = calls.outcomes.pop(0) if calls.outcomes else good_result()
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(fit_worker, "_fit_one_pixel", fake_fit)
        monkeypatch.setattr(fit_worker, "store_single_result", lambda *args: calls.stores.append(args))
        statuses = [["valid"] * 3, ["valid", "failed", "valid"], ["valid"] * 3]
        primary = make_map(statuses, centers=[[100, 110, 120], [100, 0, 120], [100, 110, 120]])
        dataset = make_dataset(primary, fit_settings={"target_peak_position": 105.0, "local_window_multiplier": 3.0})
        return calls, primary, dataset

    def test_the_neighbour_strategy_seeds_from_the_surroundings(self, setup):
        calls, primary, dataset = setup

        assert _refit_standard_pixel(dataset, primary, 1, 1, "neighbor") is True

        settings = calls.fits[0][4]
        assert settings["user_seeded_refit"] and settings["fixed_parameters"] == {}
        assert settings["fast_mode"] is False and settings["maximum_fev"] == 30000
        assert (settings["initial_peak_position"], settings["initial_fwhm"]) == (110.0, 10.0)
        assert settings["target_peak_position"] == 105.0
        assert len(calls.fits) == 1

    def test_a_recovered_pixel_is_stored_and_marked(self, setup):
        calls, primary, dataset = setup

        _refit_standard_pixel(dataset, primary, 1, 1, "neighbor")

        result, row, column, target = calls.stores[0]
        assert (row, column) == (1, 1) and target is primary
        assert result.fit_source == "batch_refit"

    def test_the_wider_window_strategy(self, setup):
        calls, primary, dataset = setup

        _refit_standard_pixel(dataset, primary, 1, 1, "relaxed")

        settings = calls.fits[0][4]
        assert settings["local_window_multiplier"] == 5.0 and settings["minimum_local_fit_points"] == 6
        assert settings["skip_automatic_peak_detection"] is True
        assert settings["initial_peak_position"] == settings["target_peak_position"] == 105.0
        assert "user_seeded_refit" not in settings

    def test_a_larger_existing_window_is_kept(self, setup):
        calls, primary, dataset = setup
        dataset.fit_settings = {"local_window_multiplier": 8.0, "minimum_local_fit_points": 4}

        _refit_standard_pixel(dataset, primary, 1, 1, "relaxed")

        settings = calls.fits[0][4]
        assert settings["local_window_multiplier"] == 8.0 and settings["minimum_local_fit_points"] == 4

    def test_both_tries_the_seeded_fit_first_and_stops_at_the_first_success(self, setup):
        calls, primary, dataset = setup

        assert _refit_standard_pixel(dataset, primary, 1, 1, "both") is True

        assert len(calls.fits) == 1 and "user_seeded_refit" in calls.fits[0][4]

    def test_both_falls_back_to_the_wider_window(self, setup):
        calls, primary, dataset = setup
        calls.outcomes[:] = [good_result(fit_status="fit_failed"), good_result()]

        assert _refit_standard_pixel(dataset, primary, 1, 1, "both") is True

        assert len(calls.fits) == 2 and "skip_automatic_peak_detection" in calls.fits[1][4]

    def test_exceptions_are_skipped(self, setup):
        calls, primary, dataset = setup
        calls.outcomes[:] = [RuntimeError("boom"), good_result()]

        assert _refit_standard_pixel(dataset, primary, 1, 1, "both") is True

    def test_when_nothing_works_nothing_is_stored(self, setup):
        calls, primary, dataset = setup
        calls.outcomes[:] = [good_result(fit_status="failed"), RuntimeError("boom")]

        assert _refit_standard_pixel(dataset, primary, 1, 1, "both") is False
        assert calls.stores == []

    def test_the_global_seed_is_used_when_there_is_no_neighbour(self, setup):
        calls, primary, dataset = setup
        primary.fit_status[:] = "failed"
        primary.fit_status[0, 0] = "valid"

        _refit_standard_pixel(dataset, primary, 2, 2, "neighbor")

        assert calls.fits[0][4]["initial_peak_position"] == 100.0

    def test_no_seed_leaves_the_initial_position_unset(self, setup):
        calls, primary, dataset = setup
        primary.fit_status[:] = "failed"
        dataset.fit_settings = {}

        _refit_standard_pixel(dataset, primary, 1, 1, "neighbor")

        assert "initial_peak_position" not in calls.fits[0][4]
        assert "target_peak_position" not in calls.fits[0][4]

    def test_the_calibrated_dataset_is_fitted_when_available(self, setup):
        calls, primary, dataset = setup
        dataset = make_dataset(primary, calibrated=True)

        _refit_standard_pixel(dataset, primary, 1, 1, "neighbor")

        assert calls.fits[0][0] is dataset.calibrated_dataset

    def test_the_original_settings_are_not_modified(self, setup):
        calls, primary, dataset = setup
        before = dict(dataset.fit_settings)

        _refit_standard_pixel(dataset, primary, 1, 1, "both")

        assert dataset.fit_settings == before


@dataclass
class Component:
    center: float
    fwhm: float
    amplitude: float = 1.0


class TestDeconvolutionPixelRefit:
    @pytest.fixture
    def setup(self, monkeypatch):
        calls = SimpleNamespace(fits=[], stores=[], scaled=[], outcomes=[])

        def fake_scale(components, axis, spectrum, roi_start, roi_end):
            calls.scaled.append((list(components), axis, spectrum, roi_start, roi_end))
            return [replace_amplitude(component) for component in components]

        def replace_amplitude(component):
            return Component(component.center, component.fwhm, 42.0)

        def fake_fit(dataset, components, row, column, **kwargs):
            calls.fits.append((components, row, column, kwargs))
            outcome = calls.outcomes.pop(0) if calls.outcomes else SimpleNamespace(r_squared=0.95)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(two_d_deconvolution, "_scale_amplitudes_to_pixel", fake_scale)
        monkeypatch.setattr(two_d_deconvolution, "fit_single_pixel_deconvolution", fake_fit)
        monkeypatch.setattr(two_d_deconvolution, "store_deconvolution_pixel_result",
                            lambda *args: calls.stores.append(args))
        components = [Component(100.0, 10.0), Component(150.0, 12.0)]
        statuses = [["valid", "valid", "valid"], ["valid", "failed", "valid"]]
        first = make_map(statuses, centers=[[100, 102, 104], [98, 0, 100]], widths=[[10, 10, 10], [10, 0, 10]])
        second = make_map(statuses, centers=[[155, 160, 165], [160, 0, 165]], widths=[[12, 12, 12], [12, 0, 12]])
        first.components = components
        first.roi_minimum, first.roi_maximum = 80.0, 180.0
        dataset = make_dataset(first, fit_settings={"component_labeling": "sorted"})
        return calls, [first, second], dataset, components

    def test_components_are_reseeded_from_each_maps_neighbours(self, setup):
        calls, maps, dataset, components = setup

        assert _refit_deconvolution_pixel(dataset, maps, 1, 1, "neighbor", 0.85) is True

        scaled_input = calls.scaled[0][0]
        assert (scaled_input[0].center, scaled_input[0].fwhm) == (100.0, 10.0)
        assert (scaled_input[1].center, scaled_input[1].fwhm) == (160.0, 12.0)
        assert calls.scaled[0][3:] == (80.0, 180.0)

    def test_the_seeded_components_are_fitted_with_the_expected_settings(self, setup):
        calls, maps, dataset, _ = setup

        _refit_deconvolution_pixel(dataset, maps, 1, 1, "neighbor", 0.85)

        components, row, column, kwargs = calls.fits[0]
        assert [c.amplitude for c in components] == [42.0, 42.0]
        assert (row, column) == (1, 1)
        assert kwargs["fit_settings"] == {"maximum_fev": 30000, "component_labeling": "sorted"}
        assert kwargs["prune_components"] is True
        assert (kwargs["roi_start"], kwargs["roi_end"], kwargs["baseline_mode"]) == (80.0, 180.0, "Constant")

    def test_the_wider_strategy_uses_the_original_components(self, setup):
        calls, maps, dataset, components = setup

        _refit_deconvolution_pixel(dataset, maps, 1, 1, "relaxed", 0.85)

        used, _, _, kwargs = calls.fits[0]
        assert used == components
        assert kwargs["fit_settings"] == {"maximum_fev": 60000, "tolerance": 1e-9, "component_labeling": "sorted"}

    def test_the_default_component_labelling_is_track(self, setup):
        calls, maps, dataset, _ = setup
        dataset.fit_settings = None

        _refit_deconvolution_pixel(dataset, maps, 1, 1, "neighbor", 0.85)

        assert calls.fits[0][3]["fit_settings"]["component_labeling"] == "track"

    def test_success_stores_the_fit_and_marks_every_map(self, setup):
        calls, maps, dataset, _ = setup

        _refit_deconvolution_pixel(dataset, maps, 1, 1, "neighbor", 0.85)

        fit, used, stored_maps, row, column, axis = calls.stores[0]
        assert stored_maps is maps and (row, column) == (1, 1) and axis.shape == (201,)
        assert [m.fit_source[1, 1] for m in maps] == ["batch_refit", "batch_refit"]
        assert maps[0].fit_source[0, 0] == "auto"

    @pytest.mark.parametrize("r_squared", [0.5, float("nan")])
    def test_a_poor_fit_is_rejected(self, setup, r_squared):
        calls, maps, dataset, _ = setup
        calls.outcomes[:] = [SimpleNamespace(r_squared=r_squared)]

        assert _refit_deconvolution_pixel(dataset, maps, 1, 1, "neighbor", 0.85) is False
        assert calls.stores == [] and maps[0].fit_source[1, 1] == "auto"

    def test_the_second_attempt_is_tried_after_a_failure(self, setup):
        calls, maps, dataset, components = setup
        calls.outcomes[:] = [RuntimeError("boom"), SimpleNamespace(r_squared=0.95)]

        assert _refit_deconvolution_pixel(dataset, maps, 1, 1, "both", 0.85) is True
        assert len(calls.fits) == 2 and calls.fits[1][0] == components

    def test_the_global_seed_covers_a_pixel_with_no_neighbours(self, setup):
        calls, maps, dataset, _ = setup
        for fit_map in maps:
            fit_map.fit_status[:] = "failed"
        maps[0].fit_status[0, 0] = maps[1].fit_status[0, 0] = "valid"

        _refit_deconvolution_pixel(dataset, maps, 1, 2, "neighbor", 0.85)

        assert calls.scaled[0][0][0].center == 100.0


class TestRefitFlaggedPixels:
    @pytest.fixture
    def standard(self, monkeypatch):
        calls = []
        monkeypatch.setattr(module, "_refit_standard_pixel",
                            lambda ds, primary, row, column, strategy: calls.append((row, column, strategy)) or row == 0)
        primary = make_map([["failed", "failed"], ["failed", "valid"]], curve_points=3)
        return calls, primary, make_dataset(primary, fit_settings={"minimum_r_squared": 0.9})

    def test_counts_attempts_and_recoveries(self, standard):
        calls, primary, dataset = standard

        summary = refit_flagged_pixels(dataset, [(0, 0), (0, 1), (1, 0)], strategy="both")

        assert (summary.attempted, summary.recovered, summary.cancelled) == (3, 2, False)
        assert [c[2] for c in calls] == ["both"] * 3

    def test_a_snapshot_is_taken_before_the_changes_and_can_undo_them(self, standard):
        calls, primary, dataset = standard

        summary = refit_flagged_pixels(dataset, [(0, 0)])
        primary.fit_status[0, 0] = "valid"
        restore_snapshot(summary.result_maps, summary.snapshot)

        assert primary.fit_status[0, 0] == "failed" and summary.result_maps == [primary]

    def test_progress_is_reported_for_every_pixel(self, standard):
        calls, primary, dataset = standard
        progress = []

        refit_flagged_pixels(dataset, [(0, 0), (0, 1)], progress_callback=lambda d, t: progress.append((d, t)))

        assert progress == [(1, 2), (2, 2)]

    def test_cancelling_stops_before_the_next_pixel(self, standard):
        calls, primary, dataset = standard
        answers = iter([False, True])

        summary = refit_flagged_pixels(dataset, [(0, 0), (0, 1), (1, 0)], cancel_check=lambda: next(answers))

        assert (summary.attempted, summary.cancelled) == (1, True)
        assert len(summary.snapshot[0]) == 3

    def test_no_pixels(self, standard):
        calls, primary, dataset = standard

        summary = refit_flagged_pixels(dataset, [])

        assert (summary.attempted, summary.recovered) == (0, 0) and calls == []

    def test_all_result_maps_are_used_when_present(self, standard):
        calls, primary, dataset = standard
        second = make_map([["failed", "failed"], ["failed", "valid"]])
        dataset.peak_result_maps = [primary, second]

        summary = refit_flagged_pixels(dataset, [(0, 0)])

        assert summary.result_maps == [primary, second] and len(summary.snapshot) == 2

    def test_deconvolution_maps_use_the_deconvolution_refit_and_the_configured_threshold(self, monkeypatch):
        seen = []
        monkeypatch.setattr(module, "_refit_deconvolution_pixel",
                            lambda ds, maps, row, column, strategy, minimum: seen.append(minimum) or True)
        primary = make_map([["failed"]])
        primary.components = [Component(1.0, 1.0)]
        dataset = make_dataset(primary, fit_settings={"minimum_r_squared": 0.9})

        refit_flagged_pixels(dataset, [(0, 0)])
        refit_flagged_pixels(dataset, [(0, 0)], minimum_r_squared=0.5)

        assert seen == [0.9, 0.5]

    def test_the_default_threshold(self, monkeypatch):
        seen = []
        monkeypatch.setattr(module, "_refit_deconvolution_pixel",
                            lambda ds, maps, row, column, strategy, minimum: seen.append(minimum) or True)
        primary = make_map([["failed"]])
        primary.components = [Component(1.0, 1.0)]

        refit_flagged_pixels(make_dataset(primary), [(0, 0)])

        assert seen == [0.85]


class TestWeakPeakRules:
    BASE = {}

    @pytest.fixture
    def dataset(self):
        return make_dataset(make_map([["no_peak"]]), noise=1.0, seed=3)

    def check(self, dataset, result, **options):
        arguments = dict(minimum_height=0.0, minimum_snr=3.0, position_tolerance=1.0)
        arguments.update(options)
        return _passes_weak_rules(result, dataset, 0, 0, 100.0, 10.0, base=self.BASE, **arguments)

    def test_a_clear_peak_passes(self, dataset):
        assert self.check(dataset, good_result(peak_amplitude=10.0))

    def test_low_signal_fits_are_also_accepted(self, dataset):
        assert self.check(dataset, good_result(fit_status="low_signal", peak_amplitude=10.0))

    @pytest.mark.parametrize("status", ["failed", "fit_failed", "no_peak"])
    def test_other_statuses_are_rejected(self, dataset, status):
        assert not self.check(dataset, good_result(fit_status=status, peak_amplitude=10.0))

    @pytest.mark.parametrize("field", ["peak_position", "fwhm", "peak_amplitude"])
    @pytest.mark.parametrize("bad", [None, np.nan, np.inf])
    def test_missing_or_non_finite_values_are_rejected(self, dataset, field, bad):
        values = dict(peak_amplitude=10.0)
        values[field] = bad

        assert not self.check(dataset, good_result(**values))

    @pytest.mark.parametrize("width", [2.4, 40.1, 0.0, -5.0])
    def test_implausible_widths_are_rejected(self, dataset, width):
        assert not self.check(dataset, good_result(fwhm=width, peak_amplitude=10.0))

    @pytest.mark.parametrize("width", [2.5, 40.0])
    def test_the_width_limits_are_inclusive(self, dataset, width):
        assert self.check(dataset, good_result(fwhm=width, peak_amplitude=10.0))

    def test_the_position_must_be_near_the_target(self, dataset):
        assert not self.check(dataset, good_result(peak_position=111.0, peak_amplitude=10.0))
        assert self.check(dataset, good_result(peak_position=111.0, peak_amplitude=10.0), position_tolerance=2.0)

    def test_the_minimum_height(self, dataset):
        assert not self.check(dataset, good_result(peak_amplitude=10.0), minimum_height=11.0)

    def test_dips_count_by_their_size(self, dataset):
        assert self.check(dataset, good_result(peak_amplitude=-10.0))

    def test_the_peak_must_stand_out_from_the_pixels_own_noise(self, dataset):
        assert not self.check(dataset, good_result(peak_amplitude=2.0))
        assert self.check(dataset, good_result(peak_amplitude=2.0), minimum_snr=1.0)

    def test_a_noiseless_pixel_cannot_be_judged(self):
        dataset = make_dataset(make_map([["no_peak"]]), noise=0.0)

        assert not self.check(dataset, good_result(peak_amplitude=10.0))

    def test_the_noise_is_measured_inside_the_roi_only(self):
        dataset = make_dataset(make_map([["no_peak"]]), noise=0.1, seed=4)
        dataset.spectral_dataset.spectra[0, 0, 60:] += np.random.default_rng(5).normal(0, 20.0, 141)

        assert self.check(dataset, good_result(peak_amplitude=2.0)) is False
        assert _passes_weak_rules(
            good_result(peak_amplitude=2.0), dataset, 0, 0, 100.0, 10.0, 0.0, 3.0, 1.0,
            {"roi_minimum": 0.0, "roi_maximum": 50.0})


class TestWeakPeakSettings:
    def test_settings(self):
        base = {"keep": 1}

        settings = _weak_peak_settings(base, 100.0, 10.0, None)

        assert settings["keep"] == 1 and base == {"keep": 1}
        assert (settings["initial_peak_position"], settings["initial_fwhm"], settings["target_peak_position"]) == (
            100.0, 10.0, 100.0)
        assert settings["user_seeded_refit"] and settings["fixed_parameters"] == {}

    def test_an_explicit_target_wins(self):
        assert _weak_peak_settings({}, 100.0, 10.0, 105.0)["target_peak_position"] == 105.0


class TestRefitWeakPeaks:
    @pytest.fixture
    def setup(self, monkeypatch):
        calls = SimpleNamespace(fits=[], stores=[], outcomes=[])

        def fake_fit(dataset, row, column, model, settings):
            calls.fits.append((dataset, row, column, model, settings))
            outcome = calls.outcomes.pop(0) if calls.outcomes else good_result(peak_amplitude=20.0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(fit_worker, "_fit_one_pixel", fake_fit)
        monkeypatch.setattr(fit_worker, "store_single_result", lambda *args: calls.stores.append(args))
        primary = make_map([["valid", "no_peak", "no_peak"]], centers=[[100, 0, 0]], widths=[[10, 0, 0]])
        return calls, primary, make_dataset(primary, fit_settings={"roi_minimum": 0.0, "roi_maximum": 200.0})

    def test_a_rescued_pixel_is_marked_and_stored(self, setup):
        calls, primary, dataset = setup

        summary = refit_weak_peaks(dataset, [(0, 1)])

        assert (summary.attempted, summary.recovered) == (1, 1)
        result, row, column, target = calls.stores[0]
        assert (row, column) == (0, 1) and target is primary
        assert result.fit_status == "valid" and result.fit_source == WEAK_PEAK_SOURCE
        assert primary.detection_p_value[0, 1] == 0.0 and primary.detection_p_value[0, 0] == 0.5

    def test_the_fit_is_seeded_from_the_typical_valid_pixel(self, setup):
        calls, primary, dataset = setup

        refit_weak_peaks(dataset, [(0, 1)])

        settings = calls.fits[0][4]
        assert (settings["initial_peak_position"], settings["initial_fwhm"]) == (100.0, 10.0)

    def test_the_configured_target_overrides_the_typical_position(self, setup):
        calls, primary, dataset = setup
        dataset.fit_settings["target_peak_position"] = 103.0

        refit_weak_peaks(dataset, [(0, 1)])

        assert calls.fits[0][4]["initial_peak_position"] == 103.0 == calls.fits[0][4]["target_peak_position"]

    def test_a_fit_that_breaks_the_rules_is_discarded(self, setup):
        calls, primary, dataset = setup
        calls.outcomes[:] = [good_result(peak_amplitude=0.1)]

        summary = refit_weak_peaks(dataset, [(0, 1)])

        assert (summary.attempted, summary.recovered) == (1, 0) and calls.stores == []
        assert primary.detection_p_value[0, 1] == 0.5

    def test_a_crashing_fit_counts_as_an_attempt_only(self, setup):
        calls, primary, dataset = setup
        calls.outcomes[:] = [RuntimeError("boom"), good_result(peak_amplitude=20.0)]

        summary = refit_weak_peaks(dataset, [(0, 1), (0, 2)])

        assert (summary.attempted, summary.recovered) == (2, 1)

    def test_the_options_are_passed_to_the_rules(self, setup):
        calls, primary, dataset = setup

        strict = refit_weak_peaks(dataset, [(0, 1)], minimum_height=1000.0)

        assert strict.recovered == 0

    def test_deconvolution_maps_are_not_handled(self, setup):
        calls, primary, dataset = setup
        primary.components = [Component(1.0, 1.0)]

        summary = refit_weak_peaks(dataset, [(0, 1)])

        assert (summary.attempted, summary.recovered) == (0, 0) and calls.fits == []
        assert len(summary.snapshot[0]) == 1

    def test_without_valid_pixels_there_is_no_reference(self, setup):
        calls, primary, dataset = setup
        primary.fit_status[:] = "no_peak"

        assert refit_weak_peaks(dataset, [(0, 1)]).attempted == 0

    def test_progress_and_cancel(self, setup):
        calls, primary, dataset = setup
        progress = []

        refit_weak_peaks(dataset, [(0, 1), (0, 2)], progress_callback=lambda d, t: progress.append((d, t)))
        answers = iter([False, True])
        summary = refit_weak_peaks(dataset, [(0, 1), (0, 2)], cancel_check=lambda: next(answers))

        assert progress == [(1, 2), (2, 2)]
        assert (summary.attempted, summary.cancelled) == (1, True)

    def test_the_calibrated_dataset_is_used_when_available(self, setup):
        calls, primary, dataset = setup
        dataset = make_dataset(primary, fit_settings={}, calibrated=True)

        refit_weak_peaks(dataset, [(0, 1)])

        assert calls.fits[0][0] is dataset.calibrated_dataset


def test_summary_is_a_plain_record():
    summary = BatchRefitSummary(1, 2, False, [], [])

    assert (summary.attempted, summary.recovered, summary.cancelled) == (1, 2, False)
