# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Sequential selection of the number of fitted peaks."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import f as f_distribution

from spectramap.analysis.one_d_model_selection import (
    CandidateDecision,
    _close_pair_problem,
    _elbow_problem,
    _failure_reason,
    _log_drop,
    _misfit_problem,
    _noise_floor_tolerance,
    estimate_noise,
    f_test_p_value,
    next_best_candidate,
    residual_structure_message,
    runs_test_z,
    select_peak_count,
)


def comp(center=50.0, fwhm=6.0, height=100.0, height_error=1.0, center_error=0.1):
    return SimpleNamespace(
        center=center, fwhm=fwhm, height=height, height_error=height_error, center_error=center_error)


def fit(rss, bic, peaks=None, status="valid", unresolved=0, parameter_count=4, fit_status="success"):
    return SimpleNamespace(
        rss=rss, bic=bic, peak_results=peaks if peaks is not None else [comp()],
        selection_status=status, unresolved_overlap_count=unresolved,
        parameter_count=parameter_count, fit_status=fit_status)


@pytest.fixture
def noise_data(rng):
    """100 points of unit white noise; sigma is estimated, so scale RSS by it."""
    x = np.arange(100.0)
    y = rng.normal(0.0, 1.0, 100)
    sigma = estimate_noise(x, y)
    return x, y, sigma, 100 * sigma ** 2


class TestEstimateNoise:
    def test_recovers_white_noise_sigma(self, rng):
        x = np.arange(2000.0)

        assert estimate_noise(x, rng.normal(0, 0.1, x.size)) == pytest.approx(0.1, rel=0.1)

    def test_a_smooth_peak_does_not_inflate_the_estimate(self, rng):
        x = np.linspace(0, 100, 2001)
        noise = rng.normal(0, 0.05, x.size)
        peak = 50 * np.exp(-0.5 * ((x - 50) / 5) ** 2)

        assert estimate_noise(x, peak + noise) == pytest.approx(estimate_noise(x, noise), rel=0.15)

    def test_is_scale_free(self, rng):
        x = np.arange(500.0)
        y = rng.normal(0, 1, x.size)

        assert estimate_noise(x, 1000.0 * y) == pytest.approx(1000.0 * estimate_noise(x, y))

    def test_unsorted_and_non_finite_points_are_handled(self, rng):
        x = np.arange(500.0)
        y = rng.normal(0, 0.1, x.size)
        order = rng.permutation(x.size)
        y_bad = y.copy()
        y_bad[10] = np.nan

        assert estimate_noise(x[order], y[order]) == pytest.approx(estimate_noise(x, y))
        assert estimate_noise(x, y_bad) == pytest.approx(0.1, rel=0.2)

    def test_isolated_spikes_are_ignored(self, rng):
        x = np.arange(1000.0)
        y = rng.normal(0, 0.1, x.size)
        spiky = y.copy()
        spiky[::97] += 50.0

        assert estimate_noise(x, spiky) == pytest.approx(estimate_noise(x, y), rel=0.1)

    def test_too_few_points(self):
        assert estimate_noise([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(np.finfo(float).eps)

    def test_perfectly_flat_data_never_gives_zero(self):
        assert estimate_noise(np.arange(50.0), np.ones(50)) > 0.0


class TestNoiseFloorTolerance:
    def test_formula(self):
        assert _noise_floor_tolerance(100) == pytest.approx(1 + 3.5 * math.sqrt(0.074))

    def test_shrinks_with_more_points(self):
        assert _noise_floor_tolerance(50) > _noise_floor_tolerance(500) > 1.0

    def test_tiny_counts_are_treated_as_three(self):
        assert _noise_floor_tolerance(0) == _noise_floor_tolerance(3)


class TestMisfitProblem:
    def test_missing_rss(self):
        assert _misfit_problem(fit(None, 0), fit(1.0, 0), 1.0, 100) is None

    def test_previous_model_already_at_the_noise_floor(self):
        reason = _misfit_problem(fit(110.0, 0), fit(100.0, -50), 1.0, 100)

        assert "already fits" in reason

    def test_too_little_misfit_removed(self):
        reason = _misfit_problem(fit(1000.0, 0), fit(600.0, -50), 1.0, 100)

        assert "removes only 44%" in reason

    def test_enough_misfit_removed(self):
        assert _misfit_problem(fit(1000.0, 0), fit(500.0, -50), 1.0, 100) is None


class TestClosePairProblem:
    def pair(self, spacing, error=0.1, fwhm=10.0):
        return fit(1.0, 0, [comp(50.0, fwhm, center_error=error), comp(50.0 + spacing, fwhm, center_error=error)],
                   unresolved=1)

    def test_no_new_unresolved_pair(self):
        assert _close_pair_problem(fit(1.0, 0, unresolved=1), fit(1.0, 0, unresolved=1)) is None

    def test_too_close_to_ever_separate(self):
        assert "only 0.40 FWHM apart" in _close_pair_problem(self.pair(4.0), fit(1.0, 0))

    def test_unavailable_uncertainty(self):
        candidate = self.pair(6.0, error=None)

        assert "uncertainty is unavailable" in _close_pair_problem(candidate, fit(1.0, 0))

    def test_centres_not_significantly_apart(self):
        assert "standard errors" in _close_pair_problem(self.pair(6.0, error=2.0), fit(1.0, 0))

    def test_a_separated_enough_pair_passes(self):
        assert _close_pair_problem(self.pair(6.0, error=0.1), fit(1.0, 0)) is None

    def test_pairs_at_or_above_the_unresolved_ratio_are_ignored(self):
        assert _close_pair_problem(self.pair(7.5), fit(1.0, 0)) is None


class TestFailureReason:
    PREVIOUS = fit(1000.0, 0.0)

    def candidate(self, **overrides):
        values = dict(rss=100.0, bic=-100.0, peaks=[comp(height=20.0, height_error=1.0)])
        values.update(overrides)
        return fit(**values)

    def test_a_good_candidate_passes(self):
        assert _failure_reason(self.candidate(), self.PREVIOUS, 1.0, 100) is None

    def test_invalid_components(self):
        assert "weak, edge, narrow or broad" in _failure_reason(
            self.candidate(status="invalid"), self.PREVIOUS, 1.0, 100)

    def test_bic_must_improve_by_ten(self):
        reason = _failure_reason(self.candidate(bic=-5.0), self.PREVIOUS, 1.0, 100)

        assert reason.startswith("BIC improved by only 5.0")

    def test_the_misfit_test_is_applied(self):
        reason = _failure_reason(self.candidate(rss=700.0), self.PREVIOUS, 1.0, 100)

        assert "removes only" in reason

    def test_every_component_must_clear_the_noise(self):
        weak = [comp(height=20.0), comp(center=70.0, height=3.0)]

        reason = _failure_reason(self.candidate(peaks=weak), self.PREVIOUS, 1.0, 100)

        assert "noise units tall" in reason

    def test_heights_must_be_statistically_significant(self):
        uncertain = [comp(height=20.0, height_error=10.0)]

        reason = _failure_reason(self.candidate(peaks=uncertain), self.PREVIOUS, 1.0, 100)

        assert "not statistically significant" in reason

    def test_dips_count_by_their_absolute_height(self):
        dips = [comp(height=-20.0, height_error=1.0)]

        assert _failure_reason(self.candidate(peaks=dips), self.PREVIOUS, 1.0, 100) is None

    def test_a_new_close_pair_is_checked_last(self):
        pair = [comp(50.0, 10.0, 20.0), comp(54.0, 10.0, 20.0)]

        reason = _failure_reason(self.candidate(peaks=pair, unresolved=1), self.PREVIOUS, 1.0, 100)

        assert "FWHM apart" in reason


class TestElbow:
    def test_log_drop(self):
        results = {1: fit(1000.0, 0), 2: fit(100.0, 0)}

        assert _log_drop(results, 2) == pytest.approx(math.log(10.0))
        assert _log_drop(results, 1) is None
        assert _log_drop({1: fit(0.0, 0), 2: fit(1.0, 0)}, 2) is None
        assert _log_drop({1: fit(None, 0), 2: fit(1.0, 0)}, 2) is None

    def test_a_real_peak_is_followed_by_a_plateau(self):
        results = {1: fit(1000.0, 0), 2: fit(100.0, 0), 3: fit(90.0, 0)}

        assert _elbow_problem(results, 2, 1.0, 100) is None

    def test_steady_improvements_suggest_the_wrong_line_shape(self):
        results = {1: fit(1000.0, 0), 2: fit(500.0, 0), 3: fit(260.0, 0)}

        assert "line shape does not match" in _elbow_problem(results, 2, 1.0, 100)

    def test_a_worse_later_model_does_not_block(self):
        results = {1: fit(1000.0, 0), 2: fit(100.0, 0), 3: fit(120.0, 0)}

        assert _elbow_problem(results, 2, 1.0, 100) is None

    def test_the_largest_model_must_be_at_the_noise_floor(self):
        results = {1: fit(1000.0, 0), 2: fit(400.0, 0)}

        assert "no larger model was tested" in _elbow_problem(results, 2, 1.0, 100)

    def test_the_largest_model_at_the_noise_floor_passes(self):
        results = {1: fit(1000.0, 0), 2: fit(105.0, 0)}

        assert _elbow_problem(results, 2, 1.0, 100) is None

    def test_the_first_model_has_no_elbow(self):
        assert _elbow_problem({1: fit(1000.0, 0)}, 1, 1.0, 100) is None


class TestSelectPeakCount:
    def scenario(self, noise_data, rss, bic):
        x, y, sigma, floor = noise_data
        results = {
            count: fit(rss[count] * floor, bic[count], [comp(height=50 * sigma, height_error=sigma)])
            for count in rss
        }
        return x, y, results

    def test_no_candidates(self):
        with pytest.raises(ValueError, match="No candidate models"):
            select_peak_count([0, 1], [0, 1], {})

    def test_a_single_candidate_is_accepted(self, noise_data):
        x, y, results = self.scenario(noise_data, {2: 1.0}, {2: 0.0})

        accepted, decisions, sigma = select_peak_count(x, y, results)

        assert accepted == 2
        assert decisions == [CandidateDecision(2, True, "simplest candidate")]
        assert sigma == pytest.approx(noise_data[2])

    def test_a_clearly_better_second_peak_is_taken_and_the_third_refused(self, noise_data):
        x, y, results = self.scenario(
            noise_data, {1: 50.0, 2: 1.0, 3: 0.98}, {1: 0.0, 2: -300.0, 3: -302.0})

        accepted, decisions, _ = select_peak_count(x, y, results)

        assert accepted == 2
        assert [d.accepted for d in decisions] == [True, True, False]
        assert decisions[1].reason == "passed all tests"
        assert decisions[2].reason.startswith("BIC improved by only 2.0")

    def test_a_marginal_second_peak_is_refused(self, noise_data):
        x, y, results = self.scenario(noise_data, {1: 1.0, 2: 0.99}, {1: 0.0, 2: -3.0})

        accepted, decisions, _ = select_peak_count(x, y, results)

        assert accepted == 1
        assert not decisions[1].accepted

    def test_after_a_refusal_later_counts_are_not_considered(self, noise_data):
        x, y, results = self.scenario(
            noise_data, {1: 1.0, 2: 0.99, 3: 0.5}, {1: 0.0, 2: -3.0, 3: -500.0})

        accepted, decisions, _ = select_peak_count(x, y, results)

        assert accepted == 1
        assert decisions[2].reason == "not considered; selection stopped at 1 peaks"

    def test_a_missing_count_stops_the_search(self, noise_data):
        x, y, results = self.scenario(noise_data, {1: 50.0, 3: 1.0}, {1: 0.0, 3: -300.0})

        accepted, decisions, _ = select_peak_count(x, y, results)

        assert accepted == 1
        assert decisions[1].reason == "the next peak count did not converge"

    def test_the_result_does_not_depend_on_the_data_scale(self, noise_data):
        x, y, results = self.scenario(
            noise_data, {1: 50.0, 2: 1.0, 3: 0.98}, {1: 0.0, 2: -300.0, 3: -302.0})
        scaled = {
            count: fit(r.rss * 1e6, r.bic, [comp(height=c.height * 1e3, height_error=c.height_error * 1e3)
                                              for c in r.peak_results])
            for count, r in results.items()
        }

        assert select_peak_count(x, y * 1e3, scaled)[0] == select_peak_count(x, y, results)[0]


class TestRunsTest:
    def test_undefined_cases(self):
        assert runs_test_z(None) is None
        assert runs_test_z([1.0, -1.0] * 4) is None
        assert runs_test_z([1.0] * 20) is None
        assert runs_test_z([0.0] * 20) is None

    def test_long_blocks_of_one_sign_give_a_strongly_negative_score(self):
        z = runs_test_z([1.0] * 20 + [-1.0] * 20)

        assert z == pytest.approx((2 - 21) / math.sqrt(20 * 19 / 39))

    def test_perfect_alternation_gives_a_positive_score(self):
        assert runs_test_z([1.0, -1.0] * 20) > 3.0

    def test_random_residuals_are_unremarkable(self, rng):
        assert abs(runs_test_z(rng.normal(size=500))) < 3.0

    def test_zeros_and_non_finite_values_are_dropped(self):
        residual = [1.0] * 10 + [0.0, np.nan] + [-1.0] * 10

        assert runs_test_z(residual) == runs_test_z([1.0] * 10 + [-1.0] * 10)


class TestResidualStructureMessage:
    def test_clean_residuals(self, rng):
        result = SimpleNamespace(durbin_watson=2.0, residual=rng.normal(size=300))

        assert residual_structure_message(result) is None

    def test_low_durbin_watson(self, rng):
        result = SimpleNamespace(durbin_watson=0.6, residual=rng.normal(size=300))

        message = residual_structure_message(result)

        assert "Durbin-Watson = 0.60" in message and "runs test" not in message
        assert "Pseudo-Voigt" in message

    def test_runs_test_alone(self):
        result = SimpleNamespace(durbin_watson=2.0, residual=[1.0] * 30 + [-1.0] * 30)

        assert "runs test z" in residual_structure_message(result)

    def test_both_reasons(self):
        result = SimpleNamespace(durbin_watson=0.5, residual=[1.0] * 30 + [-1.0] * 30)

        message = residual_structure_message(result)

        assert "Durbin-Watson" in message and "runs test" in message

    def test_missing_statistics(self):
        assert residual_structure_message(SimpleNamespace()) is None


class TestNextBestCandidate:
    def test_picks_the_lowest_bic_among_the_other_valid_fits(self):
        results = {1: fit(1, -10.0), 2: fit(1, -50.0), 3: fit(1, -60.0), 4: fit(1, -20.0)}
        decisions = {3: CandidateDecision(3, False, "BIC improved by only 3.0")}

        count, difference, reason = next_best_candidate(results, decisions, 2)

        assert count == 3
        assert difference == pytest.approx(-10.0)
        assert reason == "BIC improved by only 3.0"

    def test_an_accepted_candidate_has_no_refusal_reason(self):
        results = {1: fit(1, -10.0), 2: fit(1, -50.0)}

        assert next_best_candidate(results, {1: CandidateDecision(1, True, "x")}, 2)[2] is None

    def test_invalid_failed_and_non_finite_fits_are_excluded(self):
        results = {
            1: fit(1, -10.0, status="invalid"),
            2: fit(1, -50.0),
            3: fit(1, -90.0, fit_status="failed"),
            4: fit(1, float("nan")),
            5: fit(1, None),
        }

        assert next_best_candidate(results, {}, 2) is None

    def test_missing_recommendation(self):
        assert next_best_candidate({1: fit(1, 0.0)}, {}, 2) is None
        assert next_best_candidate({2: fit(1, None)}, {}, 2) is None


class TestFTest:
    def test_matches_the_textbook_statistic(self):
        previous, candidate = fit(100.0, 0, parameter_count=4), fit(40.0, 0, parameter_count=7)

        statistic = ((100.0 - 40.0) / 3) / (40.0 / (200 - 7))

        assert f_test_p_value(previous, candidate, 200) == pytest.approx(f_distribution.sf(statistic, 3, 193))

    def test_a_large_improvement_is_significant(self):
        assert f_test_p_value(fit(100.0, 0, parameter_count=4), fit(40.0, 0, parameter_count=7), 200) < 1e-10

    def test_a_negligible_improvement_is_not(self):
        assert f_test_p_value(fit(100.0, 0, parameter_count=4), fit(99.9, 0, parameter_count=7), 200) > 0.9

    def test_a_worse_fit_gives_one(self):
        assert f_test_p_value(fit(100.0, 0, parameter_count=4), fit(120.0, 0, parameter_count=7), 200) == 1.0

    def test_a_perfect_fit_gives_zero(self):
        assert f_test_p_value(fit(100.0, 0, parameter_count=4), fit(0.0, 0, parameter_count=7), 200) == 0.0

    @pytest.mark.parametrize("previous, candidate, points", [
        (None, fit(1.0, 0), 100),
        (fit(None, 0), fit(1.0, 0), 100),
        (fit(1.0, 0, parameter_count=None), fit(1.0, 0), 100),
        (fit(1.0, 0, parameter_count=7), fit(1.0, 0, parameter_count=7), 100),
        (fit(1.0, 0, parameter_count=4), fit(1.0, 0, parameter_count=7), 7),
    ])
    def test_undefined_cases(self, previous, candidate, points):
        assert f_test_p_value(previous, candidate, points) is None
