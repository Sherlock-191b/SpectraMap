# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Error handling and filters of the 1D multi-peak fitter helpers."""

import numpy as np
import pytest

from spectramap.analysis.one_d_peak_fitting import (
    _derivative_candidates,
    _diverse_parameter_starts,
    _parameter_errors,
    _residual_candidates,
)


class TestParameterErrors:
    def test_standard_errors_come_from_the_covariance_diagonal(self):
        assert _parameter_errors(np.diag([4.0, 9.0]), 2) == [2.0, 3.0]

    def test_no_covariance_means_unknown_errors(self):
        assert _parameter_errors(None, 3) == [None, None, None]

    def test_negative_variances_become_zero_and_non_finite_ones_unknown(self):
        assert _parameter_errors(np.diag([-1.0, np.nan, np.inf, 1.0]), 4) == [0.0, None, None, 1.0]

    @pytest.mark.parametrize("covariance", [5.0, np.zeros((2, 2, 2)), object()])
    def test_an_unusable_covariance_gives_unknown_errors(self, covariance):
        assert _parameter_errors(covariance, 3) == [None, None, None]


class TestDiverseParameterStartsRules:
    x = np.linspace(0.0, 100.0, 101)
    y = np.linspace(0.0, 10.0, 101)

    def diverse(self, starts, **options):
        return _diverse_parameter_starts([np.array(s) for s in starts], self.x, self.y, **options)

    def test_starts_within_every_tolerance_are_duplicates(self):
        result = self.diverse([[10.0, 5.0, 4.0], [11.0, 5.05, 5.0]])

        assert len(result) == 1 and result[0].tolist() == [10.0, 5.0, 4.0]

    @pytest.mark.parametrize("other", [[13.0, 5.0, 4.0], [10.0, 6.0, 4.0], [10.0, 5.0, 7.0]])
    def test_a_difference_beyond_one_tolerance_keeps_both(self, other):
        assert len(self.diverse([[10.0, 5.0, 4.0], other])) == 2

    def test_non_finite_starts_are_skipped(self):
        result = self.diverse([[np.nan, 5.0, 4.0], [10.0, np.inf, 4.0], [10.0, 5.0, 4.0]])

        assert [r.tolist() for r in result] == [[10.0, 5.0, 4.0]]

    def test_the_number_of_starts_is_capped_in_order(self):
        starts = [[10.0 * k, 5.0, 4.0] for k in range(1, 6)]

        result = self.diverse(starts, maximum_starts=3)

        assert [r[0] for r in result] == [10.0, 20.0, 30.0]

    def test_baseline_parameters_use_the_signal_range_when_the_peak_count_is_known(self):
        close, far = [10.0, 5.0, 4.0, 1.0], [10.0, 5.0, 4.0, 1.4]
        distinct = [10.0, 5.0, 4.0, 2.0]

        with_count = self.diverse([close, far, distinct], peak_count=1)
        without_count = self.diverse([close, far, distinct])

        assert len(with_count) == 2 and len(without_count) == 1

    def test_the_fourth_parameter_of_a_four_parameter_peak_has_a_fixed_tolerance(self):
        starts = [[10.0, 5.0, 4.0, 0.30], [10.0, 5.0, 4.0, 0.35], [10.0, 5.0, 4.0, 0.60]]

        result = self.diverse(starts, stride=4, peak_count=1)

        assert [r[3] for r in result] == [0.30, 0.60]

    def test_nothing_to_choose_from(self):
        assert self.diverse([]) == []


class TestDerivativeCandidatesGuards:
    def test_too_few_points_or_mismatched_arrays(self):
        assert _derivative_candidates(np.arange(10.0), np.arange(10.0), []) == []
        assert _derivative_candidates(np.arange(20.0), np.arange(15.0), []) == []

    def test_too_few_finite_points(self):
        x = np.arange(12.0)
        y = np.ones(12)
        y[:3] = np.nan

        assert _derivative_candidates(x, y, []) == []

    def test_a_signal_without_any_concave_part_has_no_candidates(self):
        x = np.linspace(0.0, 10.0, 100)

        assert _derivative_candidates(x, np.zeros_like(x), []) == []

    def test_long_spectra_with_an_even_smoothing_window_still_work(self):
        x = np.linspace(0.0, 100.0, 550)
        y = np.exp(-(((x - 50.0) / 4.0) ** 2))

        result = _derivative_candidates(x, y, [])

        assert isinstance(result, list) and all(len(item) == 2 for item in result)


class TestResidualCandidatesGuards:
    def test_too_few_points_or_mismatched_arrays(self):
        assert _residual_candidates(np.arange(5.0), np.ones(5), []) == []
        assert _residual_candidates(np.arange(20.0), np.ones(15), []) == []

    def test_too_few_finite_points(self):
        residual = np.ones(10)
        residual[:3] = np.nan

        assert _residual_candidates(np.arange(10.0), residual, []) == []
