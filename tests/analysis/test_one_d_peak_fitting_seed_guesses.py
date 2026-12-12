# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Seed handling, positive-peak guesses, pooled guesses, peak splitting and centre sets (1D multi-peak fitter)."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis import one_d_peak_fitting as module
from spectramap.analysis.one_d_peak_fitting import (
    _baseline_axis,
    _candidate_center_sets,
    _combined_model_function,
    _evaluate_model,
    _guesses_from_seed_centers,
    _initial_peak_guesses,
    _positive_peak_guesses,
    normalize_baseline_name,
    split_peak_center_sets,
)


def gaussians(x, *peaks):
    return sum(height * np.exp(-(((x - centre) / 3.0) ** 2)) for centre, height in peaks)


class TestGuessesFromSeedCenters:
    x = np.arange(101.0)

    def spikes(self, **heights):
        y = np.zeros_like(self.x)
        for position, height in heights.items():
            y[int(position[1:])] = height
        return y

    def test_without_any_other_source_the_centres_are_spread_over_the_inner_80_percent(self, monkeypatch):
        monkeypatch.setattr(module, "_initial_peak_guesses", lambda *args, **kwargs: [])

        guesses = _guesses_from_seed_centers(self.x, self.spikes(), [], 3)

        assert [g[0] for g in guesses] == pytest.approx([10.0, 50.0, 90.0]) and all(g[2] == pytest.approx(8.0) for g in guesses)

    def test_more_seeds_than_peaks_keep_the_strongest_ones(self):
        y = self.spikes(s20=1.0, s50=5.0, s80=3.0)

        guesses = _guesses_from_seed_centers(self.x, y, [20.0, 50.0, 80.0], 2)

        assert [g[0] for g in guesses] == [50.0, 80.0]

    def test_invalid_seeds_are_dropped_duplicates_merged_and_far_ones_clipped(self):
        guesses = _guesses_from_seed_centers(self.x, self.spikes(), [np.nan, 30.0, 30.0, 500.0], 2)

        assert [g[0] for g in guesses] == [30.0, 100.0]


class TestPositivePeakGuesses:
    def test_real_peaks_are_found_in_order_with_prominences(self):
        x = np.linspace(0.0, 100.0, 501)
        y = gaussians(x, (30.0, 1.0), (70.0, 0.8))

        guesses = _positive_peak_guesses(x, y, 2)

        assert [g[0] for g in guesses] == pytest.approx([30.0, 70.0], abs=0.3)
        assert guesses[0][1] == pytest.approx(1.0, abs=0.02) and all(g[3] > 0.0 and g[2] > 0.0 for g in guesses)

    def test_without_peaks_the_guesses_are_spread_across_the_axis(self, monkeypatch):
        monkeypatch.setattr(module, "_residual_peak_indices", lambda x, y, count: np.array([], dtype=int))
        x = np.arange(100.0)

        guesses = _positive_peak_guesses(x, np.zeros_like(x), 3)

        assert [g[0] for g in guesses] == [5.0, 50.0, 95.0]
        assert all(g[1] == module._EPS and g[2] == pytest.approx(8.25) and g[3] == 0.0 for g in guesses)

    def test_residual_seeds_replace_missing_peaks(self, monkeypatch):
        monkeypatch.setattr(module, "_residual_peak_indices", lambda x, y, count: np.array([70, 30]))
        x = np.arange(100.0)

        guesses = _positive_peak_guesses(x, np.zeros_like(x), 2)

        assert [g[0] for g in guesses] == [30.0, 70.0] and all(g[3] == 0.0 for g in guesses)


class TestInitialPeakGuessPooling:
    x = np.arange(100.0)

    def fake(self, positive, negative):
        return lambda x, y, count, allow_fallback=True: positive if y[0] > 0 else negative

    def test_a_positive_only_search_keeps_the_heights(self, monkeypatch):
        monkeypatch.setattr(module, "_positive_peak_guesses", lambda x, y, count: [(10.0, 5.0, 2.0, 9.0)])

        assert _initial_peak_guesses(self.x, np.ones(100), 1, "Positive only") == [(10.0, 5.0, 2.0)]

    def test_a_negative_only_search_flips_the_sign_back(self, monkeypatch):
        monkeypatch.setattr(module, "_positive_peak_guesses", lambda x, y, count: [(10.0, 5.0, 2.0, 9.0)])

        assert _initial_peak_guesses(self.x, np.ones(100), 1, "Negative only") == [(10.0, -5.0, 2.0)]

    def test_well_separated_peak_and_dip_are_both_kept(self, monkeypatch):
        monkeypatch.setattr(module, "_positive_peak_guesses", self.fake([(20.0, 5.0, 2.0, 9.0)], [(60.0, 4.0, 2.0, 8.0)]))

        guesses = _initial_peak_guesses(self.x, np.ones(100), 2, "Positive and negative")

        assert guesses == [(20.0, 5.0, 2.0), (60.0, -4.0, 2.0)]

    def test_close_candidates_are_used_only_to_fill_up_the_requested_count(self, monkeypatch):
        monkeypatch.setattr(module, "_positive_peak_guesses", self.fake([(10.0, 5.0, 2.0, 9.0)], [(10.2, 4.0, 2.0, 8.0)]))

        guesses = _initial_peak_guesses(self.x, np.ones(100), 2, "Positive and negative")

        assert guesses == [(10.0, 5.0, 2.0), (10.2, -4.0, 2.0)]

    def test_close_candidates_are_dropped_when_enough_separated_ones_exist(self, monkeypatch):
        monkeypatch.setattr(module, "_positive_peak_guesses", self.fake([(10.0, 5.0, 2.0, 9.0)], [(10.2, 4.0, 2.0, 8.0)]))

        guesses = _initial_peak_guesses(self.x, np.ones(100), 1, "Positive and negative")

        assert guesses == [(10.0, 5.0, 2.0)]


class TestSplitPeakCenterSets:
    x = np.linspace(0.0, 100.0, 101)

    def peak(self, center, fwhm):
        return SimpleNamespace(center=center, fwhm=fwhm)

    def test_one_peak_is_split_at_four_offsets(self):
        sets = split_peak_center_sets([self.peak(50.0, 10.0)], self.x, 2)

        assert sets == [[48.0, 52.0], [46.5, 53.5], [45.0, 55.0], [43.0, 57.0]]

    def test_a_split_that_lands_on_another_centre_is_skipped(self):
        peaks = [self.peak(50.0, 10.0), self.peak(45.0, 2.0)]

        sets = split_peak_center_sets(peaks, self.x, 3)

        assert sets == [[45.0, 48.0, 52.0], [45.0, 46.5, 53.5], [43.0, 45.0, 57.0]]

    def test_positions_are_kept_inside_the_axis(self):
        sets = split_peak_center_sets([self.peak(2.0, 40.0)], self.x, 2)

        assert all(0.0 <= value <= 100.0 for entry in sets for value in entry)

    def test_a_degenerate_axis_gives_nothing(self):
        assert split_peak_center_sets([self.peak(5.0, 4.0)], np.array([5.0, 5.0, 5.0]), 2) == []

    @pytest.mark.parametrize("peaks, x, target", [
        ([SimpleNamespace(center=50.0, fwhm=10.0)], np.linspace(0, 100, 11), 1),
        ([], np.linspace(0, 100, 11), 2),
        ([SimpleNamespace(center=50.0, fwhm=10.0)], np.array([1.0]), 2),
        ([SimpleNamespace(center=None, fwhm=10.0)], np.linspace(0, 100, 11), 2),
        ([SimpleNamespace(center=50.0, fwhm=np.nan)], np.linspace(0, 100, 11), 2),
        ([SimpleNamespace(center=50.0, fwhm=0.0)], np.linspace(0, 100, 11), 2),
        ([SimpleNamespace(center=50.0, fwhm=10.0)], np.linspace(0, 100, 11), 3),
    ])
    def test_cases_without_a_usable_split(self, peaks, x, target):
        assert split_peak_center_sets(peaks, x, target) == []


class TestCandidateCenterSets:
    x = np.linspace(0.0, 100.0, 1001)

    def test_two_peaks_give_the_peak_pair_and_two_default_pairs(self):
        y = gaussians(self.x, (30.0, 1.0), (70.0, 0.8))

        sets = _candidate_center_sets(self.x, y, 2)

        assert len(sets) == 3
        assert sets[0] == pytest.approx([30.0, 70.0], abs=0.2)
        assert sets[1] == pytest.approx([35.0, 65.0]) and sets[2] == pytest.approx([45.0, 55.0])

    def test_more_peaks_requested_than_exist_gives_no_sets(self):
        y = gaussians(self.x, (30.0, 1.0), (70.0, 0.8))

        assert _candidate_center_sets(self.x, y, 3) == []


class TestCombinedModelFunction:
    x = np.linspace(0.0, 100.0, 101)
    parameters = [2.0, 50.0, 10.0]

    def test_it_evaluates_the_components_with_the_given_baseline_axis(self):
        model = _combined_model_function("Gaussian", "None", 1, x0=50.0, half=50.0)

        expected = _evaluate_model(self.x, self.parameters, "Gaussian", normalize_baseline_name("None"), 1, 50.0, 50.0)

        assert np.allclose(model(self.x, *self.parameters), expected)

    def test_the_baseline_axis_defaults_to_the_data(self):
        model = _combined_model_function("Gaussian", "None", 1)
        centre, span = _baseline_axis(self.x)

        expected = _evaluate_model(self.x, self.parameters, "Gaussian", normalize_baseline_name("None"), 1, centre, span)

        assert np.allclose(model(self.x, *self.parameters), expected)

    def test_lists_are_accepted_as_the_x_values(self):
        model = _combined_model_function("Gaussian", "None", 1, x0=50.0, half=50.0)

        assert np.allclose(model(list(self.x), *self.parameters), model(self.x, *self.parameters))
