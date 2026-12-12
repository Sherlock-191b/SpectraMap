# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Automatic peak-count selection, run without any GUI."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import spectramap
from spectramap.analysis import one_d_auto_selection as module
from spectramap.analysis.one_d_auto_selection import (
    annotate_bic_improvement,
    limit_seed_center_sets,
    run_auto_selection,
)

X_VALUES = np.linspace(100.0, 200.0, 11)


class TestSeedSetLimits:
    @pytest.mark.parametrize("sets", [None, []])
    def test_no_sets_give_none(self, sets):
        assert limit_seed_center_sets(X_VALUES, sets) is None

    def test_near_duplicate_sets_are_dropped(self):
        sets = [[130.0, 170.0], [131.0, 171.0], [90.0, 200.0]]

        assert limit_seed_center_sets(X_VALUES, sets) == [[130.0, 170.0], [90.0, 200.0]]

    def test_each_set_is_sorted(self):
        assert limit_seed_center_sets(X_VALUES, [[170.0, 130.0]]) == [[130.0, 170.0]]

    def test_non_finite_sets_are_skipped(self):
        sets = [[float("nan"), 130.0], [float("inf"), 130.0], [120.0, 150.0]]

        assert limit_seed_center_sets(X_VALUES, sets) == [[120.0, 150.0]]

    def test_at_most_six_sets_are_kept_by_default(self):
        sets = [[100.0 + 100.0 * index, 120.0 + 100.0 * index] for index in range(10)]

        assert len(limit_seed_center_sets(X_VALUES, sets)) == 6

    def test_the_limit_can_be_changed(self):
        sets = [[100.0 + 100.0 * index] for index in range(5)]

        assert limit_seed_center_sets(X_VALUES, sets, maximum_sets=2) == [[100.0], [200.0]]

    def test_sets_with_one_center_are_compared_too(self):
        assert limit_seed_center_sets(X_VALUES, [[130.0], [140.0], [400.0]]) == [[130.0], [400.0]]

    def test_identical_x_values_use_an_exact_tolerance(self):
        limited = limit_seed_center_sets(np.full(5, 100.0), [[130.0], [130.0 + 1e-6], [130.0]])

        assert len(limited) == 2 and limited[0] == [130.0] and limited[1][0] == pytest.approx(130.000001)


class TestBicImprovement:
    def result(self, bic):
        return SimpleNamespace(bic=bic)

    def test_the_improvement_is_the_bic_drop(self):
        current = self.result(80.0)

        annotate_bic_improvement(current, self.result(100.0))

        assert current.bic_improvement == 20.0

    def test_a_worse_candidate_has_a_negative_improvement(self):
        current = self.result(120.0)

        annotate_bic_improvement(current, self.result(100.0))

        assert current.bic_improvement == -20.0

    @pytest.mark.parametrize("previous, current", [(None, 80.0), (SimpleNamespace(bic=None), 80.0), (SimpleNamespace(bic=100.0), None), (SimpleNamespace(bic=float("nan")), 80.0),
                                                   (SimpleNamespace(bic=100.0), float("inf"))])
    def test_a_missing_or_non_finite_bic_gives_no_improvement(self, previous, current):
        result = self.result(current)

        annotate_bic_improvement(result, previous)

        assert result.bic_improvement is None


def make_result(bic=100.0, status="success", residual=True, centers=(140.0,), selection="valid"):
    return SimpleNamespace(
        fit_status=status, bic=bic, residual=np.zeros(11) if residual else None, peak_results=[SimpleNamespace(center=c) for c in centers],
        selection_status=selection, error_message=None,
    )


class TestAutomaticSelection:
    @pytest.fixture
    def auto(self, monkeypatch):
        auto = SimpleNamespace()
        auto.x_values = X_VALUES.copy()
        auto.y_values = np.linspace(0.0, 10.0, 11)
        auto.fit_results = {count: make_result(bic=100.0 - 10.0 * count) for count in range(1, 6)}
        auto.fit_calls, auto.residual_calls, auto.derivative_calls, auto.split_calls, auto.select_calls = [], [], [], [], []
        auto.residual_candidates, auto.derivative_candidates, auto.split_sets = [], [], None
        auto.decisions = [
            SimpleNamespace(peak_count=2, accepted=True, reason=""), SimpleNamespace(peak_count=3, accepted=True, reason=""),
            SimpleNamespace(peak_count=4, accepted=False, reason="BIC did not improve"),
        ]
        auto.selection = (3, auto.decisions, 0.5)

        def fit(x_values, y_values, **kwargs):
            auto.fit_calls.append(kwargs)

            return auto.fit_results[kwargs["peak_count"]]

        monkeypatch.setattr(module, "fit_multiple_peaks", fit)
        monkeypatch.setattr(module, "residual_seed_centers", lambda *a, **k: (auto.residual_calls.append((a, k)), list(auto.residual_candidates))[1])
        monkeypatch.setattr(module, "derivative_seed_centers", lambda *a, **k: (auto.derivative_calls.append((a, k)), list(auto.derivative_candidates))[1])
        monkeypatch.setattr(module, "split_peak_center_sets", lambda *a: (auto.split_calls.append(a), auto.split_sets)[1])
        monkeypatch.setattr(module, "select_peak_count", lambda *a: (auto.select_calls.append(a), auto.selection)[1])
        auto.run = lambda *args, **kwargs: run_auto_selection(auto.x_values, auto.y_values, *args, **kwargs)

        return auto

    def test_cancelling_at_the_start_fits_nothing(self, auto):
        assert auto.run("Gaussian", "Constant", "Positive only", None, lambda: True) is None and auto.fit_calls == []

    def test_one_through_five_peaks_are_fitted_and_the_best_recommended(self, auto):
        reports = []

        outcome = auto.run("Gaussian", "Linear", "Positive only", lambda *args: reports.append(args), lambda: False)

        assert [call["peak_count"] for call in auto.fit_calls] == [1, 2, 3, 4, 5]
        assert all(call["model_name"] == "Gaussian" and call["baseline_mode"] == "Linear" and call["peak_direction"] == "Positive only" for call in auto.fit_calls)
        assert outcome["result"] is auto.fit_results[3] and outcome["recommended_peak_count"] == 3 and outcome["auto_results"] == auto.fit_results
        assert list(outcome["auto_decisions"]) == [2, 3, 4] and outcome["auto_decisions"][4] is auto.decisions[2]
        assert reports == [(0, 5, "Fitting 1 peak(s)..."), (1, 5, "Fitting 2 peak(s)..."), (2, 5, "Fitting 3 peak(s)..."), (3, 5, "Fitting 4 peak(s)..."),
                           (4, 5, "Fitting 5 peak(s)..."), (5, 5, "Selecting the best model...")]
        assert list(auto.select_calls[0][2]) == [1, 2, 3, 4, 5]

    def test_the_first_fit_has_no_seeds(self, auto):
        auto.run("Gaussian", "Constant")

        assert auto.fit_calls[0]["seed_centers"] is None and auto.fit_calls[0]["seed_center_sets"] is None

    def test_each_candidate_is_compared_with_the_previous_one(self, auto):
        auto.run("Gaussian", "Constant")

        assert auto.fit_results[1].bic_improvement is None and auto.fit_results[2].bic_improvement == 10.0

    def test_the_note_explains_where_selection_stopped(self, auto):
        outcome = auto.run("Gaussian", "Constant")

        assert outcome["selection_note"] == "Selection stopped before 4 peaks: BIC did not improve. Estimated noise level: 0.5 (data units)."

    def test_the_note_reports_that_every_count_passed(self, auto):
        auto.decisions[2].accepted = True

        outcome = auto.run("Gaussian", "Constant")

        assert outcome["selection_note"] == "All tested peak counts passed the sequential tests. Estimated noise level: 0.5 (data units)."

    def test_the_note_warns_about_a_provisional_result(self, auto):
        auto.fit_results[3].selection_status = "provisional"

        outcome = auto.run("Gaussian", "Constant")

        assert outcome["selection_note"] == "No fully valid candidate was found. The simplest successful model is shown provisionally."

    def test_the_noise_level_is_formatted_compactly(self, auto):
        auto.selection = (3, auto.decisions, 0.123456)

        assert "Estimated noise level: 0.1235 (data units)." in auto.run("Gaussian", "Constant")["selection_note"]

    def test_without_a_converged_model_it_fails(self, auto):
        for result in auto.fit_results.values():
            result.fit_status = "failed"

        with pytest.raises(RuntimeError, match="No candidate peak model converged."):
            auto.run("Gaussian", "Constant")

        assert auto.select_calls == []

    @pytest.mark.parametrize("bic", [None, float("nan"), float("inf")])
    def test_models_without_a_finite_bic_do_not_count(self, auto, bic):
        for result in auto.fit_results.values():
            result.bic = bic

        with pytest.raises(RuntimeError, match="No candidate peak model converged."):
            auto.run("Gaussian", "Constant")

    def test_a_failed_count_is_kept_but_not_offered_for_selection(self, auto):
        auto.fit_results[2] = make_result(status="failed")

        outcome = auto.run("Gaussian", "Constant")

        assert list(auto.select_calls[0][2]) == [1, 3, 4, 5] and 2 in outcome["auto_results"]
        assert auto.residual_calls[1][0][1] is auto.fit_results[1].residual

    def test_cancelling_during_the_run_stops_early(self, auto):
        answers = iter([False, False, True])

        assert auto.run("Gaussian", "Constant", is_cancelled=lambda: next(answers)) is None
        assert len(auto.fit_calls) == 2

    def test_cancelling_after_the_last_fit_skips_the_selection(self, auto):
        answers = iter([False] * 5 + [True])

        assert auto.run("Gaussian", "Constant", is_cancelled=lambda: next(answers)) is None
        assert len(auto.fit_calls) == 5 and auto.select_calls == []

    def test_later_fits_are_seeded_from_the_previous_result(self, auto):
        auto.residual_candidates = [150.0]
        auto.derivative_candidates = [150.0, 190.0]
        auto.split_sets = [[120.0, 170.0]]

        auto.run("Gaussian", "Constant", "Positive only")

        call = auto.fit_calls[1]
        assert call["seed_center_sets"] == [[140.0, 150.0], [140.0, 190.0]] and call["seed_centers"] == [140.0, 150.0]
        assert auto.residual_calls[0][0][2] == [140.0] and auto.residual_calls[0][1] == {"maximum_candidates": 2, "direction": "Positive only"}
        assert auto.derivative_calls[0][1] == {"maximum_candidates": 2, "direction": "Positive only"} and auto.split_calls[0][2] == 2

    def test_identical_x_values_compare_candidates_exactly(self, auto):
        auto.x_values = np.full(11, 100.0)
        auto.residual_candidates = [150.0]
        auto.derivative_candidates = [150.0]

        auto.run("Gaussian", "Constant")

        assert auto.fit_calls[1]["seed_center_sets"] == [[140.0, 150.0]]

    def test_split_sets_are_used_when_there_are_no_other_candidates(self, auto):
        auto.split_sets = [[120.0, 170.0]]

        auto.run("Gaussian", "Constant")

        assert auto.fit_calls[1]["seed_center_sets"] == [[120.0, 170.0]] and auto.fit_calls[1]["seed_centers"] == [120.0, 170.0]

    def test_without_any_candidates_the_fit_is_unseeded(self, auto):
        auto.run("Gaussian", "Constant")

        assert auto.fit_calls[1]["seed_centers"] is None and auto.fit_calls[1]["seed_center_sets"] is None

    def test_a_previous_result_without_a_residual_gives_no_seeds(self, auto):
        auto.fit_results[1] = make_result(bic=90.0, residual=False)
        auto.residual_candidates = [150.0]

        auto.run("Gaussian", "Constant")

        assert auto.fit_calls[1]["seed_centers"] is None and auto.fit_calls[1]["seed_center_sets"] is None and len(auto.residual_calls) == 3


class TestWithoutMocks:
    def test_two_separated_lorentzians_select_two_peaks(self, make_spectrum):
        x, y = make_spectrum(
            [("lorentzian", 40.0, 6.0, 100.0), ("lorentzian", 65.0, 6.0, 70.0)],
            x_min=0.0, x_max=100.0, points=600, noise=0.3, seed=3,
        )

        outcome = run_auto_selection(x, y, "Lorentzian", "Constant")

        assert outcome["recommended_peak_count"] == 2
        assert sorted(peak.center for peak in outcome["result"].peak_results) == pytest.approx([40.0, 65.0], abs=0.5)

    def test_the_module_imports_without_qt(self):
        source_root = Path(spectramap.__file__).resolve().parents[1]
        code = (
            "import sys; import spectramap.analysis.one_d_auto_selection; "
            "sys.exit(1 if any(name.startswith('PySide6') for name in sys.modules) else 0)"
        )

        completed = subprocess.run(
            [sys.executable, "-c", code],
            env=dict(os.environ, PYTHONPATH=str(source_root)),
            capture_output=True,
            text=True,
        )

        assert completed.returncode == 0, completed.stderr
