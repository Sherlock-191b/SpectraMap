# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D window, last part: deconvolution hand-over, fit clearing, peak detection, exports, undo and status."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QCloseEvent

from spectramap.core.constants import DUPLICATE_X_ERROR
from spectramap.core.one_d_data_models import OneDAnalysisState
from spectramap.data.one_d_loader import create_one_d_dataset_from_arrays as real_create
from spectramap.gui import one_d_window as module
from spectramap.gui.one_d_window import OneDWindow

pytestmark = pytest.mark.gui


def make_dataset(n=11, name="demo"):
    x = np.linspace(100.0, 200.0, n)

    return real_create(
        x_values=x, y_values=x * 2.0, dataset_name=name, x_label="Raman shift", y_label="Intensity", source_path="demo.csv",
        metadata={}, duplicate_policy=DUPLICATE_X_ERROR,
    )


def start(window, dataset=None, roi=None):
    dataset = dataset or make_dataset()
    state = OneDAnalysisState(dataset=dataset)

    if roi is not None:
        state.roi.start, state.roi.end = roi
        state.roi.active = True

    window.analysis_state = state
    window.current_dataset = dataset

    return state


def roi_result(n, residual=True, baseline=True, components=2):
    return SimpleNamespace(
        total_fitted_curve=np.full(n, 1.0), residual=np.full(n, 0.1) if residual else None,
        component_curves=[np.full(n, 0.5 + i) for i in range(components)], baseline_curve=np.full(n, 0.2) if baseline else None,
        r_squared=0.99, aic=1.0, bic=2.0,
    )


@pytest.fixture
def window(qtbot):
    widget = OneDWindow()
    qtbot.addWidget(widget)

    return widget


@pytest.fixture
def flow(window, monkeypatch):
    record = SimpleNamespace(messages=[], errors=[], pushed=[], applied=[])
    monkeypatch.setattr(window, "set_status_message", record.messages.append)
    monkeypatch.setattr(module, "show_error_dialog", lambda parent, title, message: record.errors.append((title, message)))
    monkeypatch.setattr(window, "push_history_state", record.pushed.append)
    monkeypatch.setattr(window, "apply_analysis_state", lambda state, fit_to_data=False: record.applied.append(state))

    return record


class FakeDeconvolutionWindow(QObject):
    fit_accepted = Signal(dict)
    instances = []

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.x_values = kwargs["x_values"]
        self.events = []
        FakeDeconvolutionWindow.instances.append(self)

    def show(self):
        self.events.append("show")

    def raise_(self):
        self.events.append("raise")

    def activateWindow(self):
        self.events.append("activate")

    def close(self):
        self.events.append("close")


class FakeSaveDialog:
    path = ""
    calls = []

    @staticmethod
    def getSaveFileName(parent, title, default_name, file_filter):
        FakeSaveDialog.calls.append((title, default_name, file_filter))

        return FakeSaveDialog.path, ""


class FakeMessageBox:
    critical_calls = []

    @staticmethod
    def critical(parent, title, message):
        FakeMessageBox.critical_calls.append((parent, title, message))


@pytest.fixture
def save_dialog(monkeypatch):
    FakeSaveDialog.path, FakeSaveDialog.calls = "", []
    FakeMessageBox.critical_calls = []
    monkeypatch.setattr(module, "QFileDialog", FakeSaveDialog)
    monkeypatch.setattr(module, "QMessageBox", FakeMessageBox)

    return FakeSaveDialog


class TestOpenDeconvolution:
    @pytest.fixture
    def opened(self, window, flow, monkeypatch):
        FakeDeconvolutionWindow.instances = []
        monkeypatch.setattr(module, "OneDDeconvolutionWindow", FakeDeconvolutionWindow)
        window.accepted = []
        monkeypatch.setattr(window, "accept_deconvolution_fit", window.accepted.append)

        return window

    def test_the_roi_data_is_handed_to_the_workbench(self, opened):
        dataset = start(opened, roi=(110.0, 190.0)).dataset

        opened.open_deconvolution_workbench()

        shown = FakeDeconvolutionWindow.instances[0]
        kwargs = shown.kwargs
        assert opened.deconvolution_window is shown and shown.events == ["show", "raise", "activate"]
        assert kwargs["x_values"].tolist() == dataset.x_values[1:10].tolist() and kwargs["y_values"].tolist() == dataset.y_values[1:10].tolist()
        assert (kwargs["x_label"], kwargs["y_label"], kwargs["roi_text"], kwargs["parent"]) == ("Raman shift", "Intensity", "ROI: 110 to 190", opened)

    def test_baseline_corrected_values_are_used_when_they_fit(self, opened):
        state = start(opened, roi=(110.0, 190.0))
        state.baseline_result = SimpleNamespace(corrected_values=np.arange(11, dtype=float))

        opened.open_deconvolution_workbench()

        assert FakeDeconvolutionWindow.instances[0].kwargs["y_values"].tolist() == list(range(1, 10))

    def test_corrected_values_of_the_wrong_length_are_ignored(self, opened):
        state = start(opened, roi=(110.0, 190.0))
        state.baseline_result = SimpleNamespace(corrected_values=np.arange(4, dtype=float))

        opened.open_deconvolution_workbench()

        assert FakeDeconvolutionWindow.instances[0].kwargs["y_values"].tolist() == state.dataset.y_values[1:10].tolist()

    def test_an_earlier_workbench_is_closed(self, opened):
        start(opened, roi=(110.0, 190.0))
        opened.open_deconvolution_workbench()
        first = opened.deconvolution_window

        opened.open_deconvolution_workbench()

        assert first.events[-1] == "close" and opened.deconvolution_window is not first

    def test_an_accepted_fit_reaches_the_main_window(self, opened):
        start(opened, roi=(110.0, 190.0))
        opened.open_deconvolution_workbench()

        opened.deconvolution_window.fit_accepted.emit({"peak_count": 2})

        assert opened.accepted == [{"peak_count": 2}]


class TestAcceptDeconvolution:
    def payload(self, n=9, **changes):
        values = {
            "fit_result": roi_result(n), "mode": "Manual", "model_name": "Gaussian", "baseline_mode": "Linear", "peak_count": 3,
            "recommended_peak_count": 2,
        }
        values.update(changes)

        return values

    def prepare(self, window, roi=(110.0, 190.0), workbench_points=9):
        state = start(window, roi=roi)
        window.deconvolution_window = SimpleNamespace(x_values=np.zeros(workbench_points))

        return state

    def test_without_a_session_nothing_happens(self, window, flow):
        window.accept_deconvolution_fit(self.payload())

        assert flow.applied == [] and flow.errors == []

    def test_a_payload_without_a_result_is_ignored(self, window, flow):
        self.prepare(window)

        window.accept_deconvolution_fit({"mode": "Manual"})

        assert flow.applied == [] and flow.errors == []

    def test_a_cleared_roi_is_reported(self, window, flow):
        state = self.prepare(window)
        state.roi.clear()

        window.accept_deconvolution_fit(self.payload())

        assert flow.errors[0][0] == "ROI Changed" and "no longer active" in flow.errors[0][1] and flow.applied == []

    def test_a_changed_roi_is_reported(self, window, flow):
        self.prepare(window, workbench_points=5)

        window.accept_deconvolution_fit(self.payload())

        assert flow.errors[0][0] == "ROI Changed" and "Reopen deconvolution" in flow.errors[0][1] and flow.applied == []

    def test_an_accepted_result_becomes_the_fit_of_a_copy_of_the_state(self, window, flow):
        original = self.prepare(window)

        window.accept_deconvolution_fit(self.payload())

        updated = window.analysis_state
        result = updated.fit_result
        assert updated is not original and original.fit_result is None
        assert result.total_fitted_curve.shape == (11,) and np.isnan(result.total_fitted_curve[0]) and result.total_fitted_curve[1] == 1.0
        assert np.isnan(result.residual[10]) and result.residual[4] == pytest.approx(0.1)
        assert len(result.component_curves) == 2 and all(c.shape == (11,) and np.isnan(c[0]) for c in result.component_curves)
        assert result.baseline_curve[4] == pytest.approx(0.2) and np.isnan(result.baseline_curve[0])
        assert flow.pushed == ["Accepted deconvolution: 3 peak(s)"] and flow.applied == [updated]
        assert flow.messages == ["ROI deconvolution accepted in the main plotter."] and window.controls.clear_fit_button.isEnabled()

    def test_a_missing_residual_and_baseline_stay_empty(self, window, flow):
        self.prepare(window)

        window.accept_deconvolution_fit(self.payload(fit_result=roi_result(9, residual=False, baseline=False)))

        result = window.analysis_state.fit_result
        assert np.all(np.isnan(result.residual)) and result.baseline_curve is None


class TestClearFit:
    def test_without_a_session_nothing_happens(self, window, flow):
        window.clear_roi_fit()

        assert flow.messages == []

    def test_without_a_fit_the_user_is_told(self, window, flow):
        start(window)

        window.clear_roi_fit()

        assert flow.messages == ["No fit result is available to clear."] and flow.applied == []

    def test_the_fit_is_removed_from_a_copy_and_its_window_closed(self, window, flow):
        original = start(window)
        original.fit_result = SimpleNamespace(r_squared=0.9)
        closed = []
        window.fit_results_window = SimpleNamespace(close=lambda: closed.append(True))
        window.controls.clear_fit_button.setEnabled(True)

        window.clear_roi_fit()

        updated = window.analysis_state
        assert updated is not original and updated.fit_result is None and original.fit_result is not None
        assert flow.pushed == ["Cleared peak fit"] and flow.applied == [updated] and flow.messages == ["Peak fit cleared."]
        assert not window.controls.clear_fit_button.isEnabled() and closed == [True] and window.fit_results_window is None

    def test_it_works_without_a_fit_window(self, window, flow):
        start(window).fit_result = SimpleNamespace(r_squared=0.9)

        window.clear_roi_fit()

        assert window.fit_results_window is None and flow.messages == ["Peak fit cleared."]


class TestPeakDetectionInput:
    def test_a_dataset_is_required(self, window):
        with pytest.raises(ValueError, match="Import a dataset before detecting peaks"):
            window._peak_detection_input_data("Full Dataset")

    def test_the_full_dataset_is_used_by_default(self, window):
        start(window)

        x_values, y_values, mask = window._peak_detection_input_data("Full Dataset")

        assert x_values is window.current_dataset.x_values and y_values is window.current_dataset.y_values and mask.all()

    def test_baseline_corrected_values_are_used_when_applied(self, window):
        state = start(window)
        corrected = np.arange(11, dtype=float)
        state.baseline_result = SimpleNamespace(corrected_values=corrected)

        assert window._peak_detection_input_data("Full Dataset")[1] is corrected

    def test_corrected_values_of_the_wrong_length_are_ignored(self, window):
        state = start(window)
        state.baseline_result = SimpleNamespace(corrected_values=np.arange(4, dtype=float))

        assert window._peak_detection_input_data("Full Dataset")[1] is window.current_dataset.y_values

    def test_the_roi_scope_selects_its_points(self, window):
        start(window, roi=(110.0, 150.0))

        x_values, y_values, mask = window._peak_detection_input_data(" Selected ROI ")

        assert x_values.tolist() == [110.0, 120.0, 130.0, 140.0, 150.0] and mask.sum() == 5

    def test_the_roi_scope_needs_an_roi(self, window):
        start(window)

        with pytest.raises(ValueError, match="Select an ROI before choosing 'Selected ROI'"):
            window._peak_detection_input_data("Selected ROI")

    def test_a_tiny_roi_is_rejected(self, window):
        start(window, roi=(110.0, 120.0))

        with pytest.raises(ValueError, match="at least three data points"):
            window._peak_detection_input_data("Selected ROI")


class TestPeakDetection:
    @pytest.fixture
    def detecting(self, window, flow, monkeypatch):
        calls = []
        state = SimpleNamespace(peaks=[])

        def fake(x_values, y_values, **kwargs):
            calls.append((x_values.copy(), y_values.copy(), kwargs))

            return list(state.peaks)

        monkeypatch.setattr(module, "detect_peaks", fake)

        return SimpleNamespace(window=window, flow=flow, calls=calls, state=state)

    def test_without_a_session_nothing_happens(self, detecting):
        detecting.window.run_peak_detection({})

        assert detecting.calls == [] and detecting.flow.messages == []

    def test_the_defaults_search_the_whole_dataset_without_limits(self, detecting):
        start(detecting.window)

        detecting.window.run_peak_detection({})

        _, _, kwargs = detecting.calls[0]
        assert kwargs == {"minimum_height": None, "minimum_distance": 1, "ignore_sharp_noise": False}

    def test_the_height_fraction_is_a_share_of_the_y_range(self, detecting):
        start(detecting.window)

        detecting.window.run_peak_detection({"height_fraction": 0.25, "ignore_sharp_noise": True})

        _, _, kwargs = detecting.calls[0]
        assert kwargs["minimum_height"] == pytest.approx(250.0) and kwargs["ignore_sharp_noise"] is True

    @pytest.mark.parametrize("level, distance", [(1, 1), (50, 6), (100, 11)])
    def test_the_spacing_level_scales_with_the_point_count(self, detecting, level, distance):
        start(detecting.window)

        detecting.window.run_peak_detection({"spacing_level": level})

        assert detecting.calls[0][2]["minimum_distance"] == distance

    def test_a_roi_search_maps_the_peaks_back_to_the_full_dataset(self, detecting):
        start(detecting.window, roi=(110.0, 190.0))
        detecting.state.peaks = [SimpleNamespace(index=0), SimpleNamespace(index=2)]

        detecting.window.run_peak_detection({"scope": "Selected ROI", "height_fraction": 0.5})

        x_values, y_values, kwargs = detecting.calls[0]
        assert x_values.size == 9 and kwargs["minimum_height"] == pytest.approx(220.0 + 0.5 * 160.0)
        assert [peak.index for peak in detecting.window.analysis_state.detected_peaks] == [1, 3]

    def test_found_peaks_are_stored_in_a_copy_and_announced(self, detecting):
        original = start(detecting.window)
        detecting.state.peaks = [SimpleNamespace(index=3), SimpleNamespace(index=7)]

        detecting.window.run_peak_detection({})

        updated = detecting.window.analysis_state
        assert updated is not original and original.detected_peaks == [] and len(updated.detected_peaks) == 2
        assert detecting.flow.pushed == ["Detected 2 peak(s)"] and detecting.flow.applied == [updated]
        assert detecting.flow.messages == ["Detected 2 peak(s)."]

    def test_no_peaks_are_reported_as_such(self, detecting):
        start(detecting.window)

        detecting.window.run_peak_detection({})

        assert detecting.flow.messages == ["No peaks matched the selected settings."] and detecting.flow.pushed == ["Detected 0 peak(s)"]

    def test_a_failure_is_reported(self, detecting):
        start(detecting.window)

        detecting.window.run_peak_detection({"scope": "Selected ROI"})

        assert detecting.flow.errors[0][0] == "Peak Detection Failed" and "Select an ROI" in detecting.flow.errors[0][1]
        assert detecting.flow.messages == ["Peak detection failed."]


class TestPeakExport:
    def peaks(self, window, count=2):
        state = start(window)
        state.detected_peaks = [SimpleNamespace(index=i) for i in range(count)]

        return state

    @pytest.fixture
    def exporter(self, window, flow, save_dialog, monkeypatch):
        calls = []
        state = SimpleNamespace(error=None)

        def fake(file_path, peaks, dataset):
            calls.append((file_path, peaks, dataset))

            if state.error:
                raise state.error

            return Path(file_path)

        monkeypatch.setattr(module, "export_detected_peaks_csv", fake)

        return SimpleNamespace(window=window, flow=flow, dialog=save_dialog, calls=calls, state=state)

    def test_without_peaks_there_is_nothing_to_export(self, exporter):
        start(exporter.window)

        exporter.window.export_detected_peaks()

        assert exporter.flow.messages == ["No detected peaks are available to export."] and exporter.dialog.calls == []

    def test_without_a_session_there_is_nothing_to_export(self, exporter):
        exporter.window.export_detected_peaks()

        assert exporter.flow.messages == ["No detected peaks are available to export."]

    def test_the_dialog_proposes_a_name_from_the_dataset(self, exporter):
        self.peaks(exporter.window)

        exporter.window.export_detected_peaks()

        assert exporter.dialog.calls == [("Export Detected Peaks", "demo_peaks.csv", "CSV Files (*.csv)")] and exporter.calls == []

    def test_a_dataset_name_with_an_extension_loses_it(self, exporter):
        state = self.peaks(exporter.window)
        exporter.window.current_dataset = make_dataset(name="sample.csv")

        exporter.window.export_detected_peaks()

        assert exporter.dialog.calls[0][1] == "sample_peaks.csv" and state is not None

    def test_the_peaks_are_exported_and_announced(self, exporter, tmp_path):
        state = self.peaks(exporter.window)
        exporter.dialog.path = str(tmp_path / "out.csv")

        exporter.window.export_detected_peaks()

        assert exporter.calls == [(str(tmp_path / "out.csv"), state.detected_peaks, exporter.window.current_dataset)]
        assert exporter.flow.messages == ["Exported 2 peak(s) to out.csv."]

    @pytest.mark.parametrize("error", [OSError("disk full"), ValueError("bad table")])
    def test_a_failed_export_is_reported_in_a_message_box(self, exporter, tmp_path, error):
        self.peaks(exporter.window)
        exporter.dialog.path = str(tmp_path / "out.csv")
        exporter.state.error = error

        exporter.window.export_detected_peaks()

        assert FakeMessageBox.critical_calls == [(exporter.window, "Export failed", str(error))] and exporter.flow.messages == []


class TestClearPeaks:
    def test_without_a_session_nothing_happens(self, window, flow):
        window.clear_detected_peaks()

        assert flow.messages == []

    def test_without_peaks_the_user_is_told(self, window, flow):
        start(window)

        window.clear_detected_peaks()

        assert flow.messages == ["No detected peaks are available to clear."] and flow.applied == []

    def test_peaks_are_cleared_in_a_copy(self, window, flow):
        original = start(window)
        original.detected_peaks = [SimpleNamespace(index=1)]

        window.clear_detected_peaks()

        updated = window.analysis_state
        assert updated is not original and updated.detected_peaks == [] and len(original.detected_peaks) == 1
        assert flow.pushed == ["Cleared detected peaks"] and flow.applied == [updated] and flow.messages == ["Detected peaks cleared."]


class TestUndoRedo:
    def manager(self, window, monkeypatch, undo=None, redo=None):
        monkeypatch.setattr(window, "history_manager", SimpleNamespace(undo=lambda: undo, redo=lambda: redo))

    def test_undo_restores_the_previous_state(self, window, flow, monkeypatch):
        previous = object()
        self.manager(window, monkeypatch, undo=previous)

        window.undo_action()

        assert flow.applied == [previous] and flow.messages == ["Restored previous analysis state."]

    def test_undo_without_history_says_so(self, window, flow, monkeypatch):
        self.manager(window, monkeypatch)

        window.undo_action()

        assert flow.applied == [] and flow.messages == ["No earlier workflow state is available."]

    def test_redo_restores_the_next_state(self, window, flow, monkeypatch):
        later = object()
        self.manager(window, monkeypatch, redo=later)

        window.redo_action()

        assert flow.applied == [later] and flow.messages == ["Restored next analysis state."]

    def test_redo_without_history_says_so(self, window, flow, monkeypatch):
        self.manager(window, monkeypatch)

        window.redo_action()

        assert flow.applied == [] and flow.messages == ["No later workflow state is available."]

    def test_the_real_history_steps_back_and_forward(self, window):
        start(window)
        window.history_manager.clear()
        window.history_manager.push_state(window.analysis_state, "First")
        window.set_roi(120.0, 150.0)

        window.undo_action()

        assert window.analysis_state.roi.active is False

        window.redo_action()

        assert window.analysis_state.roi.normalized_bounds() == (120.0, 150.0)


class TestSettingsStatusAndClose:
    def test_a_plot_setting_change_redraws_and_reports(self, window, monkeypatch):
        drawn = []
        monkeypatch.setattr(window.canvas, "set_plot_settings", drawn.append)
        settings = window.controls.get_plot_settings()

        window.on_plot_settings_changed(settings)

        assert drawn == [settings] and window.statusBar().currentMessage() == "Plot settings updated."

    def test_the_status_reaches_both_places(self, window):
        window.set_status_message("Working...")

        assert window.statusBar().currentMessage() == "Working..." and window.controls.status_label.text() == "Working..."

    def test_closing_is_always_accepted(self, window):
        event = QCloseEvent()
        event.ignore()

        window.closeEvent(event)

        assert event.isAccepted()


class TestExports:
    @pytest.fixture
    def exporting(self, window, flow, save_dialog, monkeypatch):
        calls = SimpleNamespace(csv=[], figure=[], csv_error=None, figure_error=None)

        def fake_csv(path, dataset, state):
            calls.csv.append((path, dataset, state))

            if calls.csv_error:
                raise calls.csv_error

            return Path(path)

        def fake_figure(figure, parent, dpi):
            calls.figure.append((figure, parent, dpi))

            if calls.figure_error:
                raise calls.figure_error

        monkeypatch.setattr(module, "export_one_d_csv", fake_csv)
        monkeypatch.setattr(module, "export_figure", fake_figure)

        return SimpleNamespace(window=window, flow=flow, dialog=save_dialog, calls=calls)

    def test_data_export_needs_a_dataset(self, exporting):
        exporting.window.export_raw_data()

        assert exporting.flow.errors == [("No Data Available", "Import an X-Y dataset before exporting data.")] and exporting.dialog.calls == []

    def test_the_data_dialog_proposes_a_name(self, exporting):
        start(exporting.window)

        exporting.window.export_raw_data()

        assert exporting.dialog.calls == [("Export 1D Data CSV", "demo_1d_export.csv", "CSV files (*.csv)")] and exporting.calls.csv == []

    def test_the_data_is_exported_with_its_state(self, exporting, tmp_path):
        state = start(exporting.window)
        exporting.dialog.path = str(tmp_path / "out.csv")

        exporting.window.export_raw_data()

        assert exporting.calls.csv == [(str(tmp_path / "out.csv"), state.dataset, state)] and exporting.flow.messages == ["Exported CSV: out.csv"]

    def test_a_dataset_without_analysis_can_still_be_exported(self, exporting, tmp_path):
        exporting.window.current_dataset = make_dataset()
        exporting.dialog.path = str(tmp_path / "plain.csv")

        exporting.window.export_raw_data()

        assert exporting.calls.csv[0][2] is None

    def test_a_data_export_failure_is_reported(self, exporting, tmp_path):
        start(exporting.window)
        exporting.dialog.path = str(tmp_path / "out.csv")
        exporting.calls.csv_error = OSError("disk full")

        exporting.window.export_raw_data()

        assert exporting.flow.errors == [("1D CSV Export Failed", "disk full")] and exporting.flow.messages == ["CSV export failed."]

    def test_figure_export_needs_a_dataset(self, exporting):
        exporting.window.export_figure()

        assert exporting.flow.errors == [("No Data Available", "Import an X-Y dataset before exporting a figure.")] and exporting.calls.figure == []

    def test_the_figure_is_exported_at_high_resolution(self, exporting):
        start(exporting.window)

        exporting.window.export_figure()

        assert exporting.calls.figure == [(exporting.window.canvas.figure, exporting.window, 300)]
        assert exporting.flow.messages == ["Figure export completed."]

    def test_a_figure_export_failure_is_reported(self, exporting):
        start(exporting.window)
        exporting.calls.figure_error = RuntimeError("no printer")

        exporting.window.export_figure()

        assert exporting.flow.errors == [("1D Figure Export Failed", "no printer")] and exporting.flow.messages == ["Figure export failed."]
