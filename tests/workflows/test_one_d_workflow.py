# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The complete 1D analysis without the graphical interface."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import spectramap
from spectramap.core.errors import DataValidationError, FitError
from spectramap.core.one_d_models import BaselineResult, OneDAnalysisState
from spectramap.workflows import one_d as workflow

SINGLE = [("lorentzian", 50.0, 6.0, 100.0)]
DOUBLE = [("lorentzian", 40.0, 6.0, 100.0), ("lorentzian", 65.0, 6.0, 70.0)]


@pytest.fixture
def write_spectrum(tmp_path, make_spectrum):
    def write(peaks=SINGLE, name="demo spectrum.csv", baseline=0.0, noise=0.3, seed=1):
        x, y = make_spectrum(peaks, x_min=0.0, x_max=100.0, points=1001, baseline=baseline, noise=noise, seed=seed)
        path = tmp_path / name
        np.savetxt(path, np.column_stack([x, y]), delimiter=",", header="shift,intensity", comments="")

        return path

    return write


def centers(state):
    return sorted(peak.center for peak in state.fit_result.peak_results)


class TestLoadingAndState:
    def test_two_columns_are_loaded_by_position_and_by_name(self, write_spectrum):
        path = write_spectrum()

        by_position = workflow.load_dataset(path)
        by_name = workflow.load_dataset(path, "shift", "intensity")

        assert by_position.point_count == 1001 and by_position.dataset_name == "demo spectrum"
        assert by_position.x_values[0] == 0.0 and np.array_equal(by_position.y_values, by_name.y_values)

    def test_a_new_state_has_no_roi(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum()))

        assert state.roi.active is False and state.processing_steps[0]["action"] == "Imported dataset"

    def test_the_roi_is_set_and_clamped_to_the_data(self, write_spectrum):
        dataset = workflow.load_dataset(write_spectrum())

        assert workflow.new_state(dataset, (60, 40)).roi.normalized_bounds() == (40.0, 60.0)
        assert workflow.new_state(dataset, (-10, 200)).roi.normalized_bounds() == (0.0, 100.0)
        assert workflow.new_state(dataset, (40, 60)).processing_steps[-1]["action"] == "Selected ROI"

    def test_an_empty_roi_is_rejected(self, write_spectrum):
        with pytest.raises(DataValidationError):
            workflow.new_state(workflow.load_dataset(write_spectrum()), (50, 50))


class TestBaseline:
    def test_a_full_baseline_gives_a_new_state(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum(baseline=5.0)))

        updated = workflow.apply_baseline(state, "Linear")

        assert state.baseline_result is None and updated is not state
        assert updated.baseline_result.baseline_values.size == 1001
        assert abs(float(np.mean(updated.baseline_result.baseline_values)) - 5.0) < 1.0
        assert updated.processing_steps[-1]["action"] == "Applied baseline correction"
        assert updated.baseline_result.parameters["scope"] == "Full Dataset"

    def test_an_roi_baseline_is_zero_and_untouched_outside_the_region(self, write_spectrum):
        dataset = workflow.load_dataset(write_spectrum(baseline=5.0))
        state = workflow.new_state(dataset, (40, 60))

        updated = workflow.apply_baseline(state, "Linear", scope=workflow.BASELINE_SCOPE_ROI)

        outside = ~state.roi.mask(dataset.x_values)
        result = updated.baseline_result

        assert np.all(result.baseline_values[outside] == 0.0)
        assert np.array_equal(result.corrected_values[outside], dataset.y_values[outside])
        assert result.parameters["scope"] == "Selected ROI"

    def test_an_roi_scope_needs_an_roi(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum()))

        with pytest.raises(ValueError, match="Select an ROI"):
            workflow.apply_baseline(state, "Linear", scope=workflow.BASELINE_SCOPE_ROI)

    def test_an_roi_with_too_few_points_is_rejected(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum()), (50, 50.1))

        with pytest.raises(ValueError, match="at least three"):
            workflow.apply_baseline(state, "Linear", scope=workflow.BASELINE_SCOPE_ROI)

    def test_an_unknown_scope_is_rejected(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum()))

        with pytest.raises(ValueError, match="Unknown baseline scope"):
            workflow.apply_baseline(state, "Linear", scope="Somewhere")

    def test_a_state_without_a_dataset_is_rejected(self):
        with pytest.raises(ValueError, match="no dataset"):
            workflow.apply_baseline(OneDAnalysisState(), "None")


class TestFit:
    def test_an_roi_fit_covers_the_whole_dataset_with_nan_outside(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum()), (40, 60))

        updated = workflow.fit_peaks(state, "Lorentzian", "Constant", 1)
        fit = updated.fit_result
        outside = ~state.roi.mask(state.dataset.x_values)

        assert state.fit_result is None
        assert centers(updated) == pytest.approx([50.0], abs=0.2)
        assert fit.total_fitted_curve.size == 1001 and np.all(np.isnan(fit.total_fitted_curve[outside]))
        assert np.all(np.isfinite(fit.total_fitted_curve[~outside]))
        assert fit.input_kind == "raw" and fit.roi_bounds == (40.0, 60.0) and fit.baseline_mode == "Constant"
        assert fit.fit_settings["model_name"] == "Lorentzian" and fit.fit_settings["mode"] == "Manual peak count"
        assert updated.processing_steps[-1]["action"] == "Completed peak fit"

    def test_without_an_roi_the_whole_dataset_is_fitted(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum()))

        fit = workflow.fit_peaks(state, "Lorentzian").fit_result

        assert fit.roi_bounds is None and np.all(np.isfinite(fit.total_fitted_curve))
        assert fit.fit_settings["scope"] == "Full Dataset"

    def test_baseline_corrected_data_can_be_fitted(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum(baseline=5.0)), (30, 70))
        state = workflow.apply_baseline(state, "Linear")

        updated = workflow.fit_peaks(state, "Lorentzian", "Constant", 1, fit_data_source=workflow.FIT_SOURCE_CORRECTED)

        assert updated.fit_result.input_kind == "baseline_corrected"
        assert centers(updated) == pytest.approx([50.0], abs=0.3)

    def test_the_peak_count_may_be_given_as_text(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum(DOUBLE)))

        assert centers(workflow.fit_peaks(state, "Lorentzian", "Constant", "2")) == pytest.approx([40.0, 65.0], abs=0.5)

    def test_the_automatic_selection_finds_two_peaks(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum(DOUBLE)))

        updated = workflow.fit_peaks(state, "Lorentzian", "Constant", "auto")
        details = updated.processing_steps[-1]["details"]

        assert len(updated.fit_result.peak_results) == 2 and centers(updated) == pytest.approx([40.0, 65.0], abs=0.5)
        assert details["mode"] == "Automatic peak-count selection" and details["recommended_peak_count"] == 2
        assert isinstance(details["selection_note"], str) and details["peak_count"] == 2

    def test_corrected_data_need_an_applied_baseline(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum()))

        with pytest.raises(ValueError, match="No applied baseline"):
            workflow.fit_peaks(state, "Lorentzian", fit_data_source=workflow.FIT_SOURCE_CORRECTED)

    def test_stored_corrected_data_must_match_the_dataset(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum()))
        state.baseline_result = BaselineResult(method="x", corrected_values=np.zeros(3))

        with pytest.raises(ValueError, match="does not match"):
            workflow.fit_peaks(state, "Lorentzian", fit_data_source=workflow.FIT_SOURCE_CORRECTED)

    def test_an_unknown_data_source_is_rejected(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum()))

        with pytest.raises(ValueError, match="Unknown fit data source"):
            workflow.fit_peaks(state, "Lorentzian", fit_data_source="Other")

    def test_a_region_with_too_few_points_is_rejected(self, write_spectrum):
        state = workflow.new_state(workflow.load_dataset(write_spectrum()), (50, 50.5))

        with pytest.raises(ValueError, match="at least eight"):
            workflow.fit_peaks(state, "Lorentzian")

    @pytest.mark.parametrize("message, expected", [("did not settle", "did not settle"), (None, "Fit did not converge")])
    def test_a_failed_fit_is_an_error(self, write_spectrum, monkeypatch, message, expected):
        state = workflow.new_state(workflow.load_dataset(write_spectrum()))
        monkeypatch.setattr(workflow, "fit_multiple_peaks", lambda *a, **k: SimpleNamespace(fit_status="failed", error_message=message))

        with pytest.raises(FitError, match=expected):
            workflow.fit_peaks(state, "Lorentzian")


class TestExport:
    def test_all_three_files_are_written(self, write_spectrum, tmp_path):
        state = workflow.analyze_file(write_spectrum(), roi=(40, 60))

        paths = workflow.export_results(state, tmp_path / "out" / "nested")

        assert set(paths) == {"curves", "peaks", "summary"}
        assert paths["curves"].name == "demo_spectrum_curves.csv" and "Total Fit" in paths["curves"].read_text(encoding="utf-8")
        assert "peak,center" in paths["peaks"].read_text(encoding="utf-8")
        assert json.loads(paths["summary"].read_text(encoding="utf-8"))["fit"]["peak_count"] == 1

    def test_without_a_fit_there_is_no_peak_table(self, write_spectrum, tmp_path):
        state = workflow.analyze_file(write_spectrum(), peak_count=None)

        paths = workflow.export_results(state, tmp_path, stem="plain")

        assert set(paths) == {"curves", "summary"} and paths["summary"].name == "plain_summary.json"
        assert json.loads(paths["summary"].read_text(encoding="utf-8"))["fit"] is None

    @pytest.mark.parametrize("name, expected", [("  ", "spectrum"), ("a b/c", "a_b_c"), ("ok-1_x", "ok-1_x")])
    def test_names_are_made_safe_for_files(self, name, expected):
        assert workflow._safe_stem(name) == expected


class TestAnalyzeFile:
    def test_a_raw_fit_in_one_call(self, write_spectrum):
        state = workflow.analyze_file(write_spectrum(), roi=(40, 60))

        assert state.fit_result.input_kind == "raw" and state.baseline_result is None
        assert centers(state) == pytest.approx([50.0], abs=0.2)

    def test_a_baseline_makes_the_fit_use_corrected_data(self, write_spectrum):
        state = workflow.analyze_file(write_spectrum(baseline=5.0), roi=(30, 70), baseline_method="Linear")

        assert state.baseline_result.method == "Linear" and state.fit_result.input_kind == "baseline_corrected"

    def test_the_data_source_can_be_forced_back_to_raw(self, write_spectrum):
        state = workflow.analyze_file(
            write_spectrum(baseline=5.0), roi=(30, 70), baseline_method="Linear", fit_data_source=workflow.FIT_SOURCE_RAW
        )

        assert state.fit_result.input_kind == "raw"

    def test_no_peak_count_means_no_fit(self, write_spectrum):
        assert workflow.analyze_file(write_spectrum(), peak_count=None).fit_result is None


def test_the_workflow_imports_without_qt():
    source_root = Path(spectramap.__file__).resolve().parents[1]
    code = (
        "import sys; import spectramap.workflows.one_d; "
        "sys.exit(1 if any(name.startswith('PySide6') for name in sys.modules) else 0)"
    )

    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=dict(os.environ, PYTHONPATH=str(source_root)),
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
