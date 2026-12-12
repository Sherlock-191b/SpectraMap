# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The complete 2D map analysis without the graphical interface."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import spectramap
from spectramap.core.errors import CalibrationError, FileDetectionError, FitError
from spectramap.synthetic import make_tmd_map, write_map_files
from spectramap.workflows import two_d

ROI = (390.0, 420.0)
REFERENCE_RANGE = (505.0, 535.0)


@pytest.fixture(scope="module")
def synthetic():
    return make_tmd_map(10, 8, seed=3, drift_amplitude=3.0)


@pytest.fixture(scope="module")
def calibrated_run(synthetic):
    return two_d.analyze_map(
        synthetic.dataset, ROI, known_reference_position=520.7, reference_range=REFERENCE_RANGE
    )


@pytest.fixture(scope="module")
def raw_run(synthetic):
    return two_d.analyze_map(synthetic.dataset, ROI)


@pytest.fixture(scope="module")
def two_peak_run(synthetic):
    return two_d.analyze_map(
        synthetic.dataset, (370.0, 420.0), known_reference_position=520.7,
        reference_range=REFERENCE_RANGE, peak_positions=[384.5, 404.5],
    )


def median_error(fit_map, truth_positions, mask):
    errors = np.abs(np.asarray(fit_map.peak_position, dtype=float) - truth_positions)
    selected = mask & (np.asarray(fit_map.fit_status, dtype=object) == "valid")

    return float(np.median(errors[selected])), int(selected.sum())


class TestCalibration:
    def test_every_pixel_offset_undoes_its_drift(self, synthetic, calibrated_run):
        _, calibration_map = calibrated_run

        assert int(np.count_nonzero(calibration_map.status == "valid")) == 80
        assert np.max(np.abs(calibration_map.offset + synthetic.truth["drift"])) < 0.3

    def test_a_calibration_without_valid_pixels_is_an_error(self, synthetic, monkeypatch):
        monkeypatch.setattr(
            two_d, "calibrate_dataset",
            lambda dataset, method, **kwargs: SimpleNamespace(status=np.full((8, 10), "failed", dtype=object)),
        )

        with pytest.raises(CalibrationError, match="any valid pixels"):
            two_d.calibrate_map(synthetic.dataset, 520.7, REFERENCE_RANGE)

    def test_a_reference_range_is_needed_with_a_known_position(self, synthetic):
        with pytest.raises(ValueError, match="reference range"):
            two_d.analyze_map(synthetic.dataset, ROI, known_reference_position=520.7)


class TestTargetPeak:
    def test_the_strongest_peak_is_found_in_the_mean_spectrum(self, synthetic, calibrated_run):
        application, _ = calibrated_run

        assert two_d.find_target_peak(synthetic.dataset, (370.0, 420.0)) == pytest.approx(404.5, abs=2.0)
        assert two_d.find_target_peak(application.calibrated_dataset, (370.0, 395.0)) == pytest.approx(384.5, abs=2.0)

    def test_a_reversed_roi_is_accepted(self, synthetic):
        assert two_d.find_target_peak(synthetic.dataset, (420.0, 370.0)) == pytest.approx(404.5, abs=2.0)

    @pytest.mark.parametrize("roi, message", [((400.0, 400.0), "non-zero width"), ((float("nan"), 400.0), "finite"), ((400.0, 400.2), "at least three")])
    def test_bad_rois_are_rejected(self, synthetic, roi, message):
        with pytest.raises(ValueError, match=message):
            two_d.find_target_peak(synthetic.dataset, roi)

    def test_a_roi_without_a_peak_is_an_error(self, synthetic, monkeypatch):
        monkeypatch.setattr(two_d, "detect_roi_peaks", lambda *args, **kwargs: [])

        with pytest.raises(ValueError, match="No prominent peak"):
            two_d.find_target_peak(synthetic.dataset, ROI)

    def test_a_peak_without_a_prominence_can_still_be_chosen(self, synthetic, monkeypatch):
        monkeypatch.setattr(
            two_d, "detect_roi_peaks",
            lambda *args, **kwargs: [SimpleNamespace(prominence=None, x_position=401.0), SimpleNamespace(prominence=5.0, x_position=404.0)],
        )

        assert two_d.find_target_peak(synthetic.dataset, ROI) == 404.0


class TestFit:
    def test_calibrated_positions_match_the_truth(self, synthetic, calibrated_run):
        application, _ = calibrated_run
        error, count = median_error(application.fit_result_map, synthetic.truth["a1g_position"], synthetic.truth["flake"])

        assert application.is_calibrated and application.fit_model_name == "Lorentzian"
        assert count >= 30 and error < 0.3

    def test_without_calibration_the_drift_shows_up_in_the_positions(self, synthetic, calibrated_run, raw_run):
        calibrated_error, _ = median_error(calibrated_run[0].fit_result_map, synthetic.truth["a1g_position"], synthetic.truth["flake"])
        raw_error, _ = median_error(raw_run[0].fit_result_map, synthetic.truth["a1g_position"], synthetic.truth["flake"])

        assert raw_run[1] is None and not raw_run[0].is_calibrated
        assert raw_error > 3.0 * calibrated_error

    def test_pixels_outside_the_flake_are_rejected_by_the_peak_evidence_test(self, synthetic, calibrated_run):
        status = np.asarray(calibrated_run[0].fit_result_map.fit_status, dtype=object)
        outside = ~synthetic.truth["flake"]

        assert np.mean(status[outside] == "valid") <= 0.25 and np.count_nonzero(status[outside] == "no_peak") >= 20

    def test_two_targets_give_two_maps_and_the_peak_separation(self, synthetic, two_peak_run):
        application, _ = two_peak_run
        first, second = application.peak_result_maps
        both = (
            synthetic.truth["flake"]
            & (np.asarray(first.fit_status, dtype=object) == "valid")
            & (np.asarray(second.fit_status, dtype=object) == "valid")
        )
        measured = np.asarray(second.peak_position, dtype=float) - np.asarray(first.peak_position, dtype=float)

        assert application.peak_labels == ["Peak 1", "Peak 2"] and int(both.sum()) >= 30
        assert abs(float(np.median((measured - synthetic.truth["separation"])[both]))) < 0.3

    def test_settings_are_merged_and_passed_through(self, synthetic, monkeypatch):
        captured = {}

        def fake(dataset, model, positions, settings, progress_callback=None):
            captured.update(model=model, positions=positions, settings=settings, callback=progress_callback)

            return [SimpleNamespace(fit_status=np.full((8, 10), "valid", dtype=object))]

        monkeypatch.setattr(two_d, "fit_dataset_for_peaks", fake)
        callback = object()

        application = two_d.fit_map(
            synthetic.dataset, (420.0, 390.0), peak_positions=[404.5], model_name="Gaussian",
            baseline_type="Linear", settings={"minimum_r_squared": 0.5}, progress_callback=callback,
        )

        assert captured["model"] == "Gaussian" and captured["positions"] == [404.5] and captured["callback"] is callback
        assert captured["settings"]["minimum_r_squared"] == 0.5 and captured["settings"]["baseline_type"] == "Linear"
        assert captured["settings"]["roi_minimum"] == 390.0 and captured["settings"]["roi_maximum"] == 420.0
        assert captured["settings"]["require_valid_calibration"] is False and captured["settings"]["store_fitted_curves"] is True
        assert application.fit_settings == captured["settings"] and not application.is_calibrated

    def test_the_console_summary_of_the_fit_is_not_printed(self, synthetic, monkeypatch, capsys):
        def noisy(dataset, model, positions, settings, progress_callback=None):
            print("FIT STATUS SUMMARY")

            return [SimpleNamespace(fit_status=np.full((8, 10), "valid", dtype=object))]

        monkeypatch.setattr(two_d, "fit_dataset_for_peaks", noisy)

        two_d.fit_map(synthetic.dataset, ROI, peak_positions=[404.5])

        assert capsys.readouterr().out == ""

    def test_a_map_without_any_valid_fit_is_an_error(self, synthetic, monkeypatch):
        monkeypatch.setattr(
            two_d, "fit_dataset_for_peaks",
            lambda *args, **kwargs: [SimpleNamespace(fit_status=np.full((8, 10), "no_peak", dtype=object))],
        )

        with pytest.raises(FitError, match="No pixel produced a valid fit"):
            two_d.fit_map(synthetic.dataset, ROI, peak_positions=[404.5])


class TestFiles:
    def test_a_map_is_loaded_from_its_three_files(self, synthetic, tmp_path):
        paths = write_map_files(synthetic, tmp_path)

        loaded = two_d.load_map(paths["header"], paths["x"], paths["y"])

        assert loaded.spectra.shape == synthetic.dataset.spectra.shape
        assert np.allclose(loaded.spectra, synthetic.dataset.spectra, rtol=1e-6, atol=1e-6)

    def test_a_map_is_loaded_from_a_folder(self, synthetic, tmp_path):
        write_map_files(synthetic, tmp_path / "scan", stem="s")

        loaded = two_d.load_map_folder(tmp_path / "scan")

        assert loaded.metadata.size_x == 10 and loaded.source_files["header"].endswith("s_header.txt")

    def test_a_folder_without_the_files_is_an_error(self, tmp_path):
        (tmp_path / "empty").mkdir()

        with pytest.raises(FileDetectionError, match="Could not identify the map files"):
            two_d.load_map_folder(tmp_path / "empty")

    def test_a_missing_folder_is_an_error(self, tmp_path):
        with pytest.raises(FileDetectionError):
            two_d.load_map_folder(tmp_path / "missing")

    def test_a_folder_with_an_unexplained_problem_still_reports_it(self, tmp_path, monkeypatch):
        monkeypatch.setattr(two_d, "detect_files", lambda folder: SimpleNamespace(is_complete=False, warnings=[]))

        with pytest.raises(FileDetectionError, match="were not all found"):
            two_d.load_map_folder(tmp_path)


class TestExport:
    def test_the_csv_and_the_summary_are_written(self, synthetic, calibrated_run, tmp_path):
        application, calibration_map = calibrated_run

        paths = two_d.export_map_results(application, tmp_path / "out", calibration_map=calibration_map)
        summary = json.loads(paths["summary"].read_text(encoding="utf-8"))

        assert set(paths) == {"fit_map", "summary"} and paths["fit_map"].name == "map_fit_map.csv"
        assert "# 2D Spectral Map Plotter complete fitted-data export" in paths["fit_map"].read_text(encoding="utf-8-sig")
        assert summary["dataset"]["size_x"] == 10 and summary["dataset"]["points"] == 521
        assert summary["calibration"]["valid"] == 80 and summary["calibration"]["offset"]["count"] == 80
        peak = summary["fit"]["peaks"][0]
        assert sum(peak["status_counts"].values()) == 80 and peak["valid_pixels"] >= 30
        assert peak["statistics"]["peak_position"]["mean"] == pytest.approx(404.5, abs=1.5)
        assert peak["detection"]["q_limit"] == 0.01 and peak["detection"]["pixels_at_or_below_q_limit"] >= 30
        assert summary["fit"]["calibrated"] is True and summary["fit"]["settings"]["roi_minimum"] == 390.0

    def test_the_file_names_follow_the_header_file(self, synthetic, tmp_path):
        paths = write_map_files(synthetic, tmp_path / "in", stem="sample 1")
        dataset = two_d.load_map(paths["header"], paths["x"], paths["y"])
        application = two_d.fit_map(dataset, ROI, peak_positions=[404.5], settings={"detect_before_fit": False})

        written = two_d.export_map_results(application, tmp_path / "out")

        assert written["fit_map"].name == "sample_1_header_fit_map.csv"

    def test_several_targets_also_write_the_multi_peak_csv(self, two_peak_run, tmp_path):
        application, calibration_map = two_peak_run

        paths = two_d.export_map_results(application, tmp_path, stem="pair", calibration_map=calibration_map)
        summary = json.loads(paths["summary"].read_text(encoding="utf-8"))

        assert set(paths) == {"fit_map", "multi_peak", "summary"} and paths["multi_peak"].name == "pair_peaks.csv"
        assert [section["label"] for section in summary["fit"]["peaks"]] == ["Peak 1", "Peak 2"]

    def test_a_summary_without_a_calibration_has_none(self, raw_run):
        assert two_d.build_map_summary(raw_run[0])["calibration"] is None

    def test_a_container_without_peak_maps_falls_back_to_its_main_map(self, raw_run):
        application = raw_run[0]
        stripped = SimpleNamespace(
            spectral_dataset=application.spectral_dataset, peak_result_maps=[], peak_labels=[],
            fit_result_map=application.fit_result_map, fit_model_name="Lorentzian", is_calibrated=False, fit_settings={},
        )

        assert [section["label"] for section in two_d.build_map_summary(stripped)["fit"]["peaks"]] == ["Peak 1"]


class TestStatistics:
    def test_no_values_give_none(self):
        assert two_d._statistics(np.array([np.nan])) is None

    def test_a_map_without_detection_scores_has_no_detection_section(self):
        fit_map = SimpleNamespace(
            fit_status=np.array([["valid", "no_peak"]], dtype=object), detection_p_value=None,
            peak_position=np.array([[1.0, np.nan]]), fwhm=np.array([[2.0, np.nan]]), peak_amplitude=np.array([[3.0, np.nan]]),
            peak_area=np.array([[4.0, np.nan]]), r_squared=np.array([[0.9, np.nan]]),
            fit_minimum=np.array([[390.0, np.nan]]), fit_maximum=np.array([[420.0, np.nan]]),
        )

        section = two_d._peak_section("Peak 1", fit_map, 0.01)

        assert section["detection"] is None and section["status_counts"] == {"no_peak": 1, "valid": 1}
        assert section["statistics"]["fwhm"]["mean"] == 2.0
        assert section["fit_window"]["minimum"]["mean"] == 390.0 and section["fit_window"]["maximum"]["mean"] == 420.0


def test_the_workflow_imports_without_qt():
    source_root = Path(spectramap.__file__).resolve().parents[1]
    code = (
        "import sys; import spectramap.workflows.two_d; import spectramap.synthetic; "
        "sys.exit(1 if any(name.startswith('PySide6') for name in sys.modules) else 0)"
    )

    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=dict(os.environ, PYTHONPATH=str(source_root)),
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
