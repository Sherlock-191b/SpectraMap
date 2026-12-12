# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Starting guesses, bounds and multistart candidates for the 1D multi-peak fit."""

import numpy as np
import pytest

from spectramap.analysis.one_d_peak_fitting import (
    _candidate_center_sets,
    _diverse_parameter_starts,
    _guesses_from_centers,
    _guesses_from_seed_centers,
    _guesses_from_seed_parameters,
    _initial_parameters_and_bounds,
    _initial_peak_guesses,
    _positive_peak_guesses,
    _residual_peak_indices,
)


@pytest.fixture
def two_peaks(make_spectrum):
    """Gaussians at 30 (height 10, FWHM 6) and 70 (height 6, FWHM 8) on a baseline of 2."""
    return make_spectrum(
        [("gaussian", 30.0, 6.0, 10.0), ("gaussian", 70.0, 8.0, 6.0)], baseline=2.0)


class TestInitialPeakGuesses:
    def test_two_peaks_are_found_with_their_height_and_width(self, two_peaks):
        x, y = two_peaks

        (c1, h1, w1), (c2, h2, w2) = _initial_peak_guesses(x, y, 2)

        assert (c1, c2) == (pytest.approx(30.0, abs=0.1), pytest.approx(70.0, abs=0.1))
        assert (h1, h2) == (pytest.approx(10.0, rel=0.02), pytest.approx(6.0, rel=0.02))
        assert (w1, w2) == (pytest.approx(6.0, rel=0.05), pytest.approx(8.0, rel=0.05))

    def test_guesses_are_listed_left_to_right(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 70.0, 5.0, 12.0), ("gaussian", 20.0, 5.0, 4.0)])

        centers = [guess[0] for guess in _initial_peak_guesses(x, y, 2)]

        assert centers == sorted(centers)

    def test_one_requested_peak_gives_the_most_prominent(self, two_peaks):
        x, y = two_peaks

        guesses = _initial_peak_guesses(x, y, 1)

        assert len(guesses) == 1
        assert guesses[0][0] == pytest.approx(30.0, abs=0.1)

    def test_dips_get_negative_heights(self, two_peaks):
        x, y = two_peaks

        guesses = _initial_peak_guesses(x, -y, 2, "Negative only")

        assert [round(g[0]) for g in guesses] == [30, 70]
        assert all(g[1] < 0 for g in guesses)

    def test_both_directions_find_a_peak_and_a_dip(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 5.0, 10.0), ("gaussian", 70.0, 5.0, -8.0)])

        guesses = _initial_peak_guesses(x, y, 2, "Positive and negative")

        assert [round(g[0]) for g in guesses] == [30, 70]
        assert guesses[0][1] > 0 and guesses[1][1] < 0

    def test_a_dip_before_a_peak_is_found_too(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 5.0, -8.0), ("gaussian", 70.0, 5.0, 10.0)])

        guesses = _initial_peak_guesses(x, y, 2, "Positive and negative")

        assert [round(g[0]) for g in guesses] == [30, 70]
        assert guesses[0][1] < 0 and guesses[1][1] > 0

    def test_extra_guesses_are_added_after_the_real_feature(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)])

        guesses = _initial_peak_guesses(x, y, 3, "Positive and negative")

        assert len(guesses) == 3 and any(round(g[0]) == 50 and g[1] > 0 for g in guesses)
        assert all(x[0] <= g[0] <= x[-1] for g in guesses)

    def test_without_the_fallback_only_real_peaks_are_returned(self, make_spectrum):
        from spectramap.analysis.one_d_peak_fitting import _positive_peak_guesses

        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)])

        real_only = _positive_peak_guesses(x, y, 3, allow_fallback=False)
        padded = _positive_peak_guesses(x, y, 3)

        assert len(real_only) == 1 and round(real_only[0][0]) == 50 and real_only[0][3] > 0
        assert len(padded) == 3

    def test_the_multistart_candidates_still_contain_the_peak_and_the_dip(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 5.0, 10.0), ("gaussian", 70.0, 5.0, -8.0)])

        sets = _candidate_center_sets(x, y, 2, "Positive and negative")

        assert any(np.allclose(centers, [30.0, 70.0], atol=0.2) for centers in sets)

    @pytest.mark.parametrize("count", [2, 3, 5])
    def test_always_returns_the_requested_number_of_guesses(self, make_spectrum, count):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)])

        guesses = _initial_peak_guesses(x, y, count)

        assert len(guesses) == count
        assert all(x[0] <= g[0] <= x[-1] for g in guesses)

    def test_flat_data_still_gives_guesses(self):
        x = np.linspace(0, 100, 201)

        assert len(_initial_peak_guesses(x, np.full_like(x, 3.0), 2)) == 2


class TestPositivePeakGuesses:
    def test_each_guess_carries_its_prominence(self, two_peaks):
        x, y = two_peaks

        guesses = _positive_peak_guesses(x, y, 2)

        assert all(len(guess) == 4 for guess in guesses)
        assert guesses[0][3] == pytest.approx(10.0, rel=0.02)

    def test_a_peak_on_the_very_edge_is_not_used(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 0.5, 2.0, 20.0), ("gaussian", 50.0, 6.0, 10.0)])

        guesses = _positive_peak_guesses(x, y, 1)

        assert guesses[0][0] == pytest.approx(50.0, abs=0.2)

    def test_width_is_never_below_one_and_a_half_samples(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 0.05, 10.0)])

        assert _positive_peak_guesses(x, y, 1)[0][2] >= 1.5 * 0.1 - 1e-12


class TestResidualPeakIndices:
    def test_finds_separated_peaks_by_suppressing_each_maximum(self, two_peaks):
        x, y = two_peaks

        indices = _residual_peak_indices(x, y, 2)

        assert sorted(round(x[i]) for i in indices) == [30, 70]

    def test_the_very_edges_are_excluded(self):
        x = np.linspace(0, 100, 101)

        index = _residual_peak_indices(x, x.copy(), 1)[0]

        assert 0 < index < 100


class TestSeedCenters:
    def test_given_centers_are_used_with_a_localised_width(self, two_peaks):
        x, y = two_peaks

        guesses = _guesses_from_seed_centers(x, y, [30.0, 70.0], 2)

        assert [g[0] for g in guesses] == [30.0, 70.0]
        assert [round(g[1], 1) for g in guesses] == [10.0, 6.0]
        assert [g[2] for g in guesses] == [pytest.approx(8.0)] * 2

    def test_centers_outside_the_axis_are_clipped(self, two_peaks):
        x, y = two_peaks

        centers = [g[0] for g in _guesses_from_seed_centers(x, y, [-50.0, 500.0], 2)]

        assert centers == [0.0, 100.0]

    def test_missing_seeds_are_filled_in_automatically(self, two_peaks):
        x, y = two_peaks

        centers = [g[0] for g in _guesses_from_seed_centers(x, y, [30.0], 2)]

        assert centers[0] == pytest.approx(30.0, abs=0.1)
        assert centers[1] == pytest.approx(70.0, abs=0.1)

    def test_surplus_seeds_keep_the_strongest(self, two_peaks):
        x, y = two_peaks

        centers = [g[0] for g in _guesses_from_seed_centers(x, y, [30.0, 70.0, 50.0], 2)]

        assert centers == [30.0, 70.0]

    def test_non_finite_and_repeated_seeds_are_ignored(self, two_peaks):
        x, y = two_peaks

        centers = [g[0] for g in _guesses_from_seed_centers(x, y, [30.0, 30.0, np.nan, 70.0], 2)]

        assert centers == [30.0, 70.0]


class TestSeedParameters:
    def test_defaults_come_from_the_spectrum(self, two_peaks):
        x, y = two_peaks

        guesses, mixings, flags = _guesses_from_seed_parameters(
            x, y, [{"center": 30.0}, {"center": 70.0}], 2, "Positive only")

        assert [g[0] for g in guesses] == [30.0, 70.0]
        assert guesses[0][1] == pytest.approx(10.0, rel=0.02)
        assert guesses[0][2] == pytest.approx(8.0)
        assert mixings == [0.5, 0.5]
        assert not any(any(flag.values()) for flag in flags)

    def test_user_values_win(self, two_peaks):
        x, y = two_peaks
        seeds = [{"center": 30.0, "height": 7.0, "fwhm": 4.0, "mixing": 0.2,
                  "fixed_center": True, "fixed_fwhm": True}]

        guesses, mixings, flags = _guesses_from_seed_parameters(x, y, seeds, 1, "Positive only")

        assert guesses == [(30.0, 7.0, 4.0)]
        assert mixings == [0.2]
        assert flags[0] == {"center": True, "height": False, "fwhm": True, "mixing": False}

    def test_centre_is_clipped_and_mixing_is_limited(self, two_peaks):
        x, y = two_peaks

        guesses, mixings, _ = _guesses_from_seed_parameters(
            x, y, [{"center": 500.0, "mixing": 3.0}], 1, "Positive only")

        assert guesses[0][0] == 100.0
        assert mixings == [1.0]

    @pytest.mark.parametrize("bad_width", [0.0, -2.0, np.nan])
    def test_unusable_widths_are_replaced_when_not_fixed(self, two_peaks, bad_width):
        x, y = two_peaks

        guesses, _, _ = _guesses_from_seed_parameters(
            x, y, [{"center": 30.0, "fwhm": bad_width}], 1, "Positive only")

        assert guesses[0][2] == pytest.approx(8.0)

    def test_the_number_of_seeds_must_match_the_peak_count(self, two_peaks):
        x, y = two_peaks

        with pytest.raises(ValueError, match="must equal"):
            _guesses_from_seed_parameters(x, y, [{"center": 30.0}], 2, "Positive only")

    def test_a_centre_is_required(self, two_peaks):
        x, y = two_peaks

        with pytest.raises(ValueError, match="Peak 2 needs a seed center"):
            _guesses_from_seed_parameters(
                x, y, [{"center": 30.0}, {"height": 3.0}], 2, "Positive only")

    @pytest.mark.parametrize("seed, message", [
        ({"center": 30.0, "fixed_height": True}, "height"),
        ({"center": 30.0, "fixed_fwhm": True}, "FWHM"),
        ({"center": 30.0, "fixed_fwhm": True, "fwhm": 0.0}, "FWHM"),
        ({"center": 30.0, "fixed_mixing": True}, "mixing"),
    ])
    def test_a_fixed_value_needs_a_value(self, two_peaks, seed, message):
        x, y = two_peaks

        with pytest.raises(ValueError, match=message):
            _guesses_from_seed_parameters(x, y, [seed], 1, "Positive only")


class TestGuessesFromCenters:
    def test_height_from_the_spectrum_and_a_shared_width(self, two_peaks):
        x, y = two_peaks

        guesses = _guesses_from_centers(x, y, np.array([30.0, 70.0]))

        assert [g[0] for g in guesses] == [30.0, 70.0]
        assert [round(g[1], 1) for g in guesses] == [10.0, 6.0]
        assert [g[2] for g in guesses] == [pytest.approx(12.5)] * 2


class TestInitialParametersAndBounds:
    GUESSES = [(30.0, 10.0, 6.0), (70.0, 6.0, 8.0)]

    def test_layout_and_bounds_for_gaussians(self, two_peaks):
        x, y = two_peaks
        span = y.max() - y.min()

        parameters, lower, upper = _initial_parameters_and_bounds(
            x, y, self.GUESSES, "Constant", "Gaussian", "Positive only")

        assert parameters.tolist()[:6] == [30.0, 10.0, 6.0, 70.0, 6.0, 8.0]
        assert parameters[6] == pytest.approx(y.min())
        assert lower[:3].tolist() == pytest.approx([0.0, 0.0, 0.01])
        assert upper[:3].tolist() == pytest.approx([100.0, 10 * span, 100.0])
        assert lower[6] == pytest.approx(y.min() - 5 * span)
        assert upper[6] == pytest.approx(y.max() + 5 * span)

    def test_pseudo_voigt_adds_a_mixing_parameter_limited_to_zero_one(self, two_peaks):
        x, y = two_peaks

        parameters, lower, upper = _initial_parameters_and_bounds(
            x, y, self.GUESSES, "None", "Pseudo-Voigt", "Positive only", mixings=[0.2, 7.0])

        assert parameters.size == 8
        assert parameters[3] == 0.2 and parameters[7] == 1.0
        assert (lower[3], upper[3]) == (0.0, 1.0)

    def test_default_mixing_is_one_half(self, two_peaks):
        x, y = two_peaks

        parameters, _, _ = _initial_parameters_and_bounds(
            x, y, self.GUESSES, "None", "Pseudo-Voigt")

        assert parameters[3] == 0.5

    @pytest.mark.parametrize("baseline, extra", [("None", 0), ("Constant", 1), ("Linear", 2), ("Quadratic", 3)])
    def test_baseline_coefficient_count(self, two_peaks, baseline, extra):
        x, y = two_peaks

        parameters, lower, upper = _initial_parameters_and_bounds(
            x, y, self.GUESSES, baseline, "Gaussian")

        assert parameters.size == lower.size == upper.size == 6 + extra

    def test_slopes_are_limited_to_ten_data_spans(self, two_peaks):
        x, y = two_peaks
        span = y.max() - y.min()

        _, lower, upper = _initial_parameters_and_bounds(x, y, self.GUESSES, "Linear", "Gaussian")

        assert (lower[7], upper[7]) == pytest.approx((-10 * span, 10 * span))

    def test_dips_have_negative_height_bounds(self, two_peaks):
        x, y = two_peaks
        span = y.max() - y.min()

        _, lower, upper = _initial_parameters_and_bounds(
            x, y, [(30.0, -5.0, 6.0)], "None", "Gaussian", "Negative only")

        assert (lower[1], upper[1]) == pytest.approx((-10 * span, 0.0))

    def test_automatic_guesses_start_inside_their_bounds(self, two_peaks):
        x, y = two_peaks
        guesses = _initial_peak_guesses(x, y, 2)

        for model in ("Gaussian", "Pseudo-Voigt"):
            parameters, lower, upper = _initial_parameters_and_bounds(
                x, y, guesses, "Linear", model)

            assert np.all(parameters >= lower) and np.all(parameters <= upper)


class TestDiverseStarts:
    def test_near_duplicates_are_removed(self, two_peaks):
        x, y = two_peaks
        starts = [
            np.array([30.0, 10.0, 6.0, 2.0]),
            np.array([30.3, 10.05, 6.5, 2.2]),
            np.array([40.0, 10.0, 6.0, 2.0]),
        ]

        kept = _diverse_parameter_starts(starts, x, y, stride=3, peak_count=1)

        assert len(kept) == 2
        assert kept[1][0] == 40.0

    def test_a_different_baseline_makes_a_start_distinct(self, two_peaks):
        x, y = two_peaks
        starts = [np.array([30.0, 10.0, 6.0, 2.0]), np.array([30.0, 10.0, 6.0, 5.0])]

        assert len(_diverse_parameter_starts(starts, x, y, stride=3, peak_count=1)) == 2

    def test_non_finite_starts_are_dropped(self, two_peaks):
        x, y = two_peaks
        starts = [np.array([30.0, np.nan, 6.0, 2.0]), np.array([30.0, 10.0, 6.0, 2.0])]

        assert len(_diverse_parameter_starts(starts, x, y, stride=3, peak_count=1)) == 1

    def test_the_number_of_starts_is_limited(self, two_peaks):
        x, y = two_peaks
        starts = [np.array([10.0 + 5.0 * i, 10.0, 6.0, 2.0]) for i in range(15)]

        kept = _diverse_parameter_starts(starts, x, y, maximum_starts=4, stride=3, peak_count=1)

        assert len(kept) == 4
        assert [k[0] for k in kept] == [10.0, 15.0, 20.0, 25.0]

    def test_the_first_of_two_duplicates_is_kept(self, two_peaks):
        x, y = two_peaks
        first = np.array([30.0, 10.0, 6.0, 2.0])

        kept = _diverse_parameter_starts([first, first + 0.01], x, y, stride=3, peak_count=1)

        assert kept[0] is not None and kept[0].tolist() == first.tolist()

    def test_empty_input(self, two_peaks):
        x, y = two_peaks

        assert _diverse_parameter_starts([], x, y) == []


class TestCandidateCenterSets:
    def test_the_two_strongest_peaks_come_first(self, two_peaks):
        x, y = two_peaks

        sets = _candidate_center_sets(x, y, 2)

        assert sets[0].tolist() == pytest.approx([30.0, 70.0])

    def test_two_peak_searches_add_two_fixed_fraction_starts(self, two_peaks):
        x, y = two_peaks

        sets = _candidate_center_sets(x, y, 2)

        assert any(np.allclose(s, [35.0, 65.0]) for s in sets)
        assert any(np.allclose(s, [45.0, 55.0]) for s in sets)

    def test_flat_data_only_has_the_fraction_starts(self):
        x = np.linspace(0, 100, 201)

        sets = _candidate_center_sets(x, np.full_like(x, 1.0), 2)

        assert [s.tolist() for s in sets] == [pytest.approx([35.0, 65.0]), pytest.approx([45.0, 55.0])]

    def test_three_peaks(self, make_spectrum):
        x, y = make_spectrum([
            ("gaussian", 20.0, 4.0, 8.0), ("gaussian", 50.0, 4.0, 10.0), ("gaussian", 80.0, 4.0, 6.0)])

        sets = _candidate_center_sets(x, y, 3)

        assert sets[0].tolist() == pytest.approx([20.0, 50.0, 80.0])

    def test_each_set_is_sorted_and_has_the_right_size(self, two_peaks):
        x, y = two_peaks

        for count in (1, 2):
            for centers in _candidate_center_sets(x, y, count):
                assert centers.size == count
                assert centers.tolist() == sorted(centers.tolist())

    def test_no_two_sets_are_nearly_identical(self, two_peaks):
        x, y = two_peaks

        sets = _candidate_center_sets(x, y, 2)

        for index, first in enumerate(sets):
            for second in sets[index + 1:]:
                assert not np.allclose(first, second, rtol=0.0, atol=0.1)

    def test_dips_are_found_with_the_negative_direction(self, two_peaks):
        x, y = two_peaks

        sets = _candidate_center_sets(x, -y, 2, "Negative only")

        assert sets[0].tolist() == pytest.approx([30.0, 70.0])
