"""The compatibility module for 1D fit statistics."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis import fit_statistics as core
from spectramap.analysis import one_d_statistics as stats

Y = np.array([1.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0, 7.0, 6.0, 8.0])
FIT = Y + np.array([0.1, -0.1, 0.2, -0.2, 0.1, 0.0, -0.1, 0.1, 0.0, -0.1])
UNCERTAINTIES = np.linspace(0.1, 0.3, Y.size)


class TestReExports:
    @pytest.mark.parametrize("name", [
        "calculate_aic", "calculate_aicc", "calculate_adjusted_r_squared", "calculate_bic",
        "calculate_durbin_watson", "calculate_r_squared", "calculate_residual_variance",
        "calculate_rmse", "calculate_rss",
    ])
    def test_the_old_names_are_the_new_functions(self, name):
        assert getattr(stats, name) is getattr(core, name)

    def test_every_exported_name_exists(self):
        for name in stats.__all__:
            assert hasattr(stats, name), name


class TestReducedChiSquared:
    def test_without_uncertainties_it_is_the_residual_variance(self):
        rss = float(np.sum((Y - FIT) ** 2))

        assert stats.calculate_reduced_chi_squared(Y, FIT, 3) == pytest.approx(rss / (Y.size - 3))
        assert stats.calculate_reduced_chi_squared(Y, FIT, 3) == pytest.approx(
            core.calculate_residual_variance(Y, FIT, 3))

    def test_with_uncertainties_it_is_the_weighted_version(self):
        weighted = stats.calculate_reduced_chi_squared(Y, FIT, 3, UNCERTAINTIES)

        assert weighted == pytest.approx(core.calculate_reduced_chi_squared(Y, FIT, 3, UNCERTAINTIES))
        assert weighted != pytest.approx(stats.calculate_reduced_chi_squared(Y, FIT, 3))


class TestFitStatistics:
    def test_contains_everything_the_core_module_reports(self):
        result = stats.calculate_fit_statistics(Y, FIT, 3)

        assert set(core.calculate_fit_statistics(Y, FIT, 3)) <= set(result)

    def test_reduced_chi_squared_follows_this_modules_definition(self):
        result = stats.calculate_fit_statistics(Y, FIT, 3)

        assert result["reduced_chi_squared"] == pytest.approx(stats.calculate_reduced_chi_squared(Y, FIT, 3))

    def test_uncertainties_are_passed_through(self):
        result = stats.calculate_fit_statistics(Y, FIT, 3, UNCERTAINTIES)

        assert result["reduced_chi_squared"] == pytest.approx(
            stats.calculate_reduced_chi_squared(Y, FIT, 3, UNCERTAINTIES))


def candidate(bic, status="success"):
    return SimpleNamespace(bic=bic, fit_status=status)


class TestCompareCandidateModels:
    def test_the_lowest_bic_wins(self):
        best = candidate(-50.0)

        assert stats.compare_candidate_models([candidate(-10.0), best, candidate(5.0)]) is best

    @pytest.mark.parametrize("status", ["success", "valid"])
    def test_both_accepted_statuses(self, status):
        only = candidate(1.0, status)

        assert stats.compare_candidate_models([only]) is only

    @pytest.mark.parametrize("bad", [
        candidate(-100.0, "failed"),
        candidate(-100.0, "invalid"),
        candidate(-100.0, None),
        candidate(None),
        candidate(float("nan"), "success"),
        candidate(float("-inf"), "success"),
        candidate(float("inf"), "success"),
        None,
    ])
    def test_unusable_candidates_are_skipped(self, bad):
        good = candidate(10.0)

        assert stats.compare_candidate_models([bad, good]) is good

    def test_nothing_usable(self):
        assert stats.compare_candidate_models([]) is None
        assert stats.compare_candidate_models([None, candidate(1.0, "failed")]) is None

    def test_a_tie_keeps_the_first(self):
        first, second = candidate(2.0), candidate(2.0)

        assert stats.compare_candidate_models([first, second]) is first

    def test_works_on_a_generator(self):
        assert stats.compare_candidate_models(candidate(b) for b in (3.0, 1.0, 2.0)).bic == 1.0

    def test_an_object_without_the_attributes_is_ignored(self):
        assert stats.compare_candidate_models([SimpleNamespace()]) is None
