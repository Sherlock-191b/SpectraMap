# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Reproducible accuracy checks on synthetic maps."""

import csv
import json
import math

import pytest

from spectramap import cli, validation
from spectramap.core.errors import CalibrationError, FitError

NAMES = (
    "recovery_vs_noise", "overlap_bias", "calibration_accuracy", "detection_performance",
    "r_squared_limit", "scenario_recovery", "pl_resolution", "independent_comparison", "measured_recovery", "runtime_scaling",
)


class TestRecovery:
    def test_a_clean_map_is_recovered_accurately(self):
        (row,) = validation.recovery_vs_noise((3.0,), (8, 6), seed=1)

        assert row["noise"] == 3.0 and row["snr"] == pytest.approx(200.0)
        assert row["recovery_rate"] > 0.95 and row["false_positive_pixels"] == 0
        assert abs(row["position_bias"]) < 0.1 and row["position_rmse"] < 0.15
        assert abs(row["fwhm_bias_percent"]) < 1.5 and abs(row["height_bias_percent"]) < 1.5
        assert row["calibration_residual_std"] < 0.1

    def test_a_failed_analysis_counts_as_nothing_recovered(self, monkeypatch):
        def fail(*args, **kwargs):
            raise FitError("no pixel produced a valid fit")

        monkeypatch.setattr(validation.two_d, "analyze_map", fail)

        (row,) = validation.recovery_vs_noise((3.0,), (6, 5), seed=0)

        assert row["recovered_pixels"] == 0 and row["recovery_rate"] == 0.0 and row["flake_pixels"] > 0
        assert math.isnan(row["position_bias"]) and math.isnan(row["calibration_residual_std"])


class TestOverlap:
    def test_the_bias_needs_a_close_neighbour_and_a_wide_window(self):
        rows = validation.overlap_bias((20.0, 100.0), (1.5, 3.0), (8, 6), seed=2)
        bias = {(row["separation"], row["window_multiplier"]): abs(row["fwhm_bias_percent"]) for row in rows}

        assert len(rows) == 4
        assert bias[(20.0, 3.0)] > 2.0
        assert bias[(20.0, 3.0)] > 2.0 * bias[(20.0, 1.5)]
        assert bias[(100.0, 3.0)] < 0.5


class TestCalibration:
    def test_the_drift_is_removed_to_a_small_fraction_of_the_grid_step(self):
        (row,) = validation.calibration_accuracy((2.0,), (3000.0,), (8, 6), seed=1)

        assert row["valid_pixels"] == row["pixels"] == 48 and row["snr"] == pytest.approx(1000.0)
        assert row["residual_std"] < 0.1 and row["residual_max"] < 0.2

    def test_a_failed_calibration_is_reported_without_numbers(self, monkeypatch):
        def fail(*args, **kwargs):
            raise CalibrationError("no valid pixels")

        monkeypatch.setattr(validation.two_d, "calibrate_map", fail)

        (row,) = validation.calibration_accuracy((2.0,), (100.0,), (6, 5), seed=0)

        assert row["valid_pixels"] == 0 and row["pixels"] == 30 and math.isnan(row["residual_std"])


class TestDetection:
    def test_a_strong_peak_is_found_and_a_weak_one_is_not(self):
        strong, weak = validation.detection_performance((600.0, 5.0), 15.0, (10, 8), 1, seed=1)

        assert strong["snr"] == pytest.approx(40.0) and strong["repeats"] == 1
        assert strong["power_q10"] > 0.95 and strong["power_q01"] > 0.9 and strong["fdp_q10"] <= 0.15
        assert weak["power_q10"] < strong["power_q10"] - 0.3

    def test_a_threshold_without_detections_has_no_false_discoveries(self):
        (row,) = validation.detection_performance((0.0,), 15.0, (6, 5), 1, seed=1)

        assert row["power_q01"] == 0.0 and row["fdp_q01"] == 0.0 and row["fpr_q01"] == 0.0


class TestRunAndReport:
    def test_the_quick_grid_is_smaller_and_the_seed_is_passed_on(self, monkeypatch):
        calls = {}

        def stub(name):
            def run(*args):
                calls.setdefault(name, []).append(args)

                return [{"value": 1.0}]

            return run

        for name in NAMES:
            monkeypatch.setattr(validation, name, stub(name))

        quick = validation.run_experiments(quick=True, seed=5)
        validation.run_experiments(quick=False, seed=5)

        assert set(quick) == set(NAMES)
        assert len(calls["recovery_vs_noise"][0][0]) < len(calls["recovery_vs_noise"][1][0])
        assert calls["recovery_vs_noise"][0][2] == 5 and calls["overlap_bias"][1][3] == 5
        assert calls["calibration_accuracy"][0][3] == 5 and calls["detection_performance"][1][4] == 5
        assert calls["r_squared_limit"][0][3] == 5 and calls["scenario_recovery"][1][3] == 5
        assert calls["pl_resolution"][0][3] == 5
        assert calls["independent_comparison"][0][2] == 5 and calls["runtime_scaling"][1][1] == 5
        assert calls["measured_recovery"][0][2] == 5

    def test_results_are_written_as_csv_and_a_summary(self, tmp_path):
        results = {"alpha": [{"a": 1, "b": 2.5}, {"a": 2, "b": math.nan}], "beta": []}

        paths = validation.write_results(results, tmp_path / "out", quick=True, seed=3)
        rows = list(csv.DictReader(paths["alpha"].open(encoding="utf-8", newline="")))
        summary = json.loads(paths["summary"].read_text(encoding="utf-8"))

        assert len(rows) == 2 and rows[0]["b"] == "2.5" and rows[1]["b"] == "nan" and paths["beta"].exists()
        assert summary["quick"] is True and summary["seed"] == 3 and summary["rows"] == {"alpha": 2, "beta": 0}
        assert summary["grid"]["repeats"] == 1 and summary["files"]["alpha"] == "alpha.csv"

    def test_the_full_grid_is_named_in_a_full_summary(self, tmp_path):
        paths = validation.write_results({"alpha": [{"a": 1}]}, tmp_path)

        assert json.loads(paths["summary"].read_text(encoding="utf-8"))["grid"]["repeats"] == 8

    def test_the_tables_are_aligned_text(self):
        text = validation.format_results({"alpha": [{"a": 1, "b": 2.123456}], "empty": []})

        assert "alpha (1 rows)" in text and "2.123" in text and "empty (0 rows)" in text
        assert text.splitlines()[1].split() == ["a", "b"]

    def test_the_command_runs_the_quick_validation(self, tmp_path, capsys):
        code = cli.main(["validate", "--output-dir", str(tmp_path / "v"), "--quick", "--seed", "1"])
        out = capsys.readouterr().out

        assert code == 0 and "recovery_vs_noise" in out and "detection_performance" in out
        assert (tmp_path / "v" / "overlap_bias.csv").exists() and (tmp_path / "v" / "validation_summary.json").exists()
        assert (tmp_path / "v" / "overlap_bias.png").exists() and "figure_overlap_bias" in out
        assert (tmp_path / "v" / "validation_report.md").exists() and "Wrote report" in out


class TestScoring:
    def test_a_successful_analysis_without_valid_pixels_in_the_flake_has_no_metrics(self):
        import numpy as np
        from types import SimpleNamespace

        fit_map = SimpleNamespace(fit_status=np.full((2, 2), "no_peak", dtype=object))
        truth = {"flake": np.array([[True, False], [True, False]])}

        row = validation.score_fit(fit_map, truth)

        assert row["flake_pixels"] == 2 and row["recovered_pixels"] == 0 and row["recovery_rate"] == 0.0
        assert row["false_positive_pixels"] == 0
        assert math.isnan(row["position_bias"]) and math.isnan(row["height_bias_percent"])


class TestRSquaredLimit:
    def test_a_lower_limit_keeps_the_fits_of_a_noisy_map(self):
        strict, relaxed = validation.r_squared_limit((100.0,), (0.85, 0.4), (8, 6), seed=1)

        assert strict["snr"] == pytest.approx(6.0) and strict["minimum_r_squared"] == 0.85
        assert strict["recovery_rate"] < 0.3 and relaxed["recovery_rate"] > 0.9
        assert abs(relaxed["fwhm_bias_percent"]) < 15.0 and relaxed["position_rmse"] < 0.5


class TestScenarios:
    def test_every_scenario_is_recovered_at_the_default_noise(self):
        rows = validation.scenario_recovery(None, (1.0,), 1, 0)

        assert len(rows) == 15 and sum(row["failures"] for row in rows) == 0

        for row in rows:
            limit = 1.0 if row["technique"] == "raman" else 0.02
            assert abs(row["center_bias"]) < limit, row["scenario"]

    def test_a_named_scenario_gives_one_row_per_line_and_noise_level(self):
        rows = validation.scenario_recovery(("raman_mos2_on_sio2",), (1.0, 10.0), 2, 3)

        assert [(row["line"], row["noise"]) for row in rows] == [
            ("MoS2 E2g", 3.0), ("MoS2 A1g", 3.0), ("MoS2 E2g", 30.0), ("MoS2 A1g", 30.0),
        ]
        low, high = rows[0], rows[2]
        assert low["snr"] == pytest.approx(400.0 / 3.0) and low["true_center"] == 384.5 and low["repeats"] == 2
        assert high["center_rmse"] > low["center_rmse"]

    def test_failed_fits_are_counted_and_leave_no_numbers(self, monkeypatch):
        def fail(*args, **kwargs):
            raise ValueError("cannot fit")

        monkeypatch.setattr(validation, "analyze_file", fail)

        (row,) = validation.scenario_recovery(("raman_hbn_on_sio2",), (1.0,), 2, 0)

        assert row["failures"] == 2 and math.isnan(row["center_bias"]) and math.isnan(row["fwhm_bias_percent"])

    def test_a_wrong_number_of_fitted_peaks_counts_as_a_failure(self, monkeypatch):
        monkeypatch.setattr(validation, "_fit_centers", lambda *args: [(404.5, 5.5)])

        rows = validation.scenario_recovery(("raman_mos2_on_sio2",), (1.0,), 1, 0)

        assert [row["failures"] for row in rows] == [1, 1] and math.isnan(rows[0]["center_rmse"])

    def test_a_fitted_peak_without_a_width_is_a_failure(self, monkeypatch):
        class State:
            fit_result = object()

        monkeypatch.setattr(validation, "analyze_file", lambda *args, **kwargs: State())
        monkeypatch.setattr(validation, "peak_table_rows", lambda fit: [{"center": 1366.0, "fwhm": None}])

        (row,) = validation.scenario_recovery(("raman_hbn_on_sio2",), (1.0,), 1, 0)

        assert row["failures"] == 1


class TestUncertainty:
    @pytest.fixture
    def stubbed(self, monkeypatch):
        class State:
            fit_result = object()

        monkeypatch.setattr(validation, "analyze_file", lambda *args, **kwargs: State())

        def rows(center_error):
            monkeypatch.setattr(
                validation, "peak_table_rows",
                lambda fit: [{"center": 1366.5, "fwhm": 12.0, "center_error": center_error}],
            )

            return validation.scenario_recovery(("raman_hbn_on_sio2",), (1.0,), 2, 0)[0]

        return rows

    def test_a_large_reported_error_covers_the_actual_one(self, stubbed):
        row = stubbed(100.0)

        assert row["reported_center_error"] == 100.0 and row["coverage_2sigma"] == 1.0

    def test_a_tiny_reported_error_does_not_cover_it(self, stubbed):
        assert stubbed(0.01)["coverage_2sigma"] == 0.0

    def test_a_missing_uncertainty_leaves_no_numbers(self, stubbed):
        row = stubbed(None)

        assert math.isnan(row["reported_center_error"]) and math.isnan(row["coverage_2sigma"])
        assert row["failures"] == 0 and row["center_bias"] == pytest.approx(1366.5 - 1366.0)


class TestPlResolution:
    def test_a_well_separated_narrow_pair_is_resolved(self):
        (row,) = validation.pl_resolution((60.0,), (30.0,), 2, 0)

        assert row["failures"] == 0 and row["separation_over_width"] == pytest.approx(2.0)
        assert row["exciton_rmse_mev"] < 5.0 and row["trion_rmse_mev"] < 8.0

    def test_failed_fits_are_counted_and_leave_no_numbers(self, monkeypatch):
        def fail(*args):
            raise ValueError("cannot fit")

        monkeypatch.setattr(validation, "_fit_centers", fail)

        (row,) = validation.pl_resolution((30.0,), (45.0,), 2, 0)

        assert row["failures"] == 2 and math.isnan(row["exciton_bias_mev"]) and math.isnan(row["trion_rmse_mev"])

    def test_a_single_fitted_peak_counts_as_a_failure(self, monkeypatch):
        monkeypatch.setattr(validation, "_fit_centers", lambda *args: [(1.86, 0.05, 0.001)])

        (row,) = validation.pl_resolution((30.0,), (45.0,), 1, 0)

        assert row["failures"] == 1 and math.isnan(row["exciton_rmse_mev"])


class TestComparison:
    def test_the_fits_agree_with_a_plain_scipy_fit_of_the_same_points(self):
        (row,) = validation.independent_comparison((3.0,), (8, 6), seed=1)

        assert row["compared_pixels"] == row["fitted_pixels"] > 20
        assert row["center_difference_max"] < 0.02 and row["width_difference_max"] < 0.02
        assert row["spectramap_ms_per_pixel"] > 0 and row["independent_ms_per_pixel"] > 0

    def test_failed_independent_fits_leave_no_numbers(self, monkeypatch):
        def fail(*args, **kwargs):
            raise RuntimeError("no convergence")

        monkeypatch.setattr(validation, "curve_fit", fail)

        (row,) = validation.independent_comparison((3.0,), (6, 5), seed=1)

        assert row["compared_pixels"] == 0 and row["fitted_pixels"] > 0
        assert math.isnan(row["center_difference_median"]) and math.isnan(row["width_difference_max"])


class TestRuntimeAndEnvironment:
    def test_the_time_is_measured_per_map_size(self):
        rows = validation.runtime_scaling(((6, 5), (8, 6)), seed=0)

        assert [row["pixels"] for row in rows] == [30, 48]
        assert all(row["fit_seconds"] > 0 and row["calibration_seconds"] > 0 for row in rows)
        assert rows[0]["ms_per_pixel"] == pytest.approx(
            1000.0 * (rows[0]["calibration_seconds"] + rows[0]["fit_seconds"]) / 30
        )

    def test_the_summary_records_the_environment(self, tmp_path):
        paths = validation.write_results({"alpha": [{"a": 1}]}, tmp_path)
        environment = json.loads(paths["summary"].read_text(encoding="utf-8"))["environment"]

        assert set(environment) == {"python", "platform", "numpy", "scipy"} and environment["python"].count(".") == 2

    def test_the_figures_can_be_skipped(self, tmp_path, capsys):
        code = cli.main(["validate", "--output-dir", str(tmp_path / "v"), "--quick", "--no-figures"])
        out = capsys.readouterr().out

        assert code == 0 and "figure_" not in out and not list((tmp_path / "v").glob("*.png"))


class TestMeasuredScenarios:
    def test_the_lines_are_recovered_at_the_signal_to_noise_of_the_data(self):
        rows = validation.measured_recovery((40.0,), 2, 0)

        assert {row["scenario"] for row in rows} == {"measured_mos2_600", "measured_mos2_fine", "measured_hbn_600"}
        assert len(rows) == 5 and all(row["failures"] == 0 for row in rows)
        assert all(row["center_rmse"] < 0.5 for row in rows)

        (hbn,) = [row for row in rows if row["scenario"] == "measured_hbn_600"]

        assert hbn["snr"] == pytest.approx(40.0) and hbn["true_fwhm"] == 10.5

    def test_failed_fits_are_counted_and_leave_no_numbers(self, monkeypatch):
        def fail(*args):
            raise ValueError("cannot fit")

        monkeypatch.setattr(validation, "_fit_centers", fail)

        rows = validation.measured_recovery((10.0,), 2, 0)

        assert all(row["failures"] == 2 and math.isnan(row["center_rmse"]) for row in rows)

    def test_a_wrong_number_of_fitted_peaks_is_a_failure(self, monkeypatch):
        monkeypatch.setattr(validation, "_fit_centers", lambda *args: [(383.0, 7.3, 0.1)])

        rows = validation.measured_recovery((10.0,), 1, 0)

        assert all(row["failures"] == 1 for row in rows if row["scenario"] != "measured_hbn_600")
        assert all(row["failures"] == 0 for row in rows if row["scenario"] == "measured_hbn_600")
