# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The main window, last part: manual peaks, target resolution, workflow summary, calibration, fitting and heat-map hand-over."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QMessageBox

from spectramap.core.data_models import ApplicationDataset, HeaderMetadata, SpectralDataset
from spectramap.core.two_d_data_models import SpectralPeakCandidate
from spectramap.gui import main_window as module
from spectramap.gui.main_window import MainWindow

pytestmark = pytest.mark.gui

AXIS = np.linspace(100.0, 200.0, 11)
EM_DASH = "\u2014"
EN_DASH = "\u2013"

IMPORT_METHODS = [
    "update_generate_button_state", "set_detected_peaks", "set_reference_peak_candidates", "enable_calibration_controls", "set_workflow_status",
]

GETTERS = {
    "get_selected_target_peak_id": None, "get_selected_fit_model": "Gaussian", "get_selected_baseline_type": "Constant",
    "get_selected_calibration_method": "None / Raw relative axis", "get_reference_range": (100.0, 200.0), "get_known_reference_position": 520.0,
}


def metadata():
    return HeaderMetadata(
        size_x=3, size_y=2, size_graph=11, scan_width=3.0, scan_height=2.0, scan_origin_x=0.0, scan_origin_y=0.0, scan_origin_z=0.0,
        scan_unit="um", x_axis_unit="cm-1", data_unit="counts",
    )


def make_spectra():
    spectra = np.arange(2 * 3 * 11, dtype=float).reshape(2, 3, 11)
    spectra[0, 0, :] += 1000.0

    return spectra


def make_dataset():
    return SpectralDataset(
        metadata=metadata(), spectral_axis=AXIS, spectra=make_spectra(), x_coordinates=np.zeros((2, 3)), y_coordinates=np.zeros((2, 3)),
        source_files={"x": "x.txt"},
    )


def peak(peak_id, x, prominence=None):
    return SpectralPeakCandidate(peak_id=peak_id, index=0, x_position=x, y_position=1.0, prominence=prominence)


def result_map(valid=2, minimum=(100.0, np.nan), maximum=(200.0, 150.0), baseline=None, partial=False):
    status = np.array(["valid"] * valid + ["failed"], dtype=object)

    return SimpleNamespace(
        fit_status=status, fit_minimum=np.array(minimum), fit_maximum=np.array(maximum), baseline_mode=baseline, is_quick_validation=partial,
    )


class FakeProgress(QObject):
    canceled = Signal()
    instances = []

    def __init__(self, text="", cancel_text="", minimum=0, maximum=0, parent=None):
        super().__init__()
        self.init_args = (text, cancel_text, minimum, maximum, parent)
        self.title, self.auto_close, self.labels, self.maximum, self.value, self.events = None, None, [], None, None, []
        FakeProgress.instances.append(self)

    def setWindowTitle(self, title):
        self.title = title

    def setAutoClose(self, value):
        self.auto_close = value

    def setLabelText(self, text):
        self.labels.append(text)

    def setMaximum(self, value):
        self.maximum = value

    def setValue(self, value):
        self.value = value

    def show(self):
        self.events.append("show")

    def close(self):
        self.events.append("close")

    def deleteLater(self):
        self.events.append("deleteLater")


class FakeThread(QObject):
    started = Signal()
    finished = Signal()
    instances = []

    def __init__(self, parent=None):
        super().__init__(parent)
        self.events = []
        FakeThread.instances.append(self)

    def start(self):
        self.events.append("start")

    def quit(self):
        self.events.append("quit")

    def deleteLater(self):
        self.events.append("deleteLater")


class FakeWorkerBase(QObject):
    instances = []

    def __init__(self, *args):
        super().__init__()
        self.args, self.events, self.moved_to = args, [], None
        type(self).instances.append(self)

    def moveToThread(self, thread):
        self.moved_to = thread

    def run(self):
        self.events.append("run")

    def deleteLater(self):
        self.events.append("deleteLater")


class FakeCalibrationWorker(FakeWorkerBase):
    completed = Signal(object, object)
    failed = Signal(str)
    instances = []


class FakeFitWorker(FakeWorkerBase):
    progress_changed = Signal(int, int)
    status_changed = Signal(str)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    instances = []

    def request_cancel(self):
        self.events.append("cancel")


class FakeLoadWorker(FakeWorkerBase):
    completed = Signal(object)
    failed = Signal(str)
    instances = []


class FakeBusy:
    instances = []

    def __init__(self, parent, text):
        self.args, self.events = (parent, text), []
        FakeBusy.instances.append(self)

    def show(self):
        self.events.append("show")

    def close(self):
        self.events.append("close")

    def deleteLater(self):
        self.events.append("deleteLater")


class FakeHeatmap:
    instances = []

    def __init__(self, dataset, parent):
        self.dataset, self.parent_window, self.events, self.visible = dataset, parent, [], False
        self.controls = SimpleNamespace(available=[], set_available_peaks=lambda *args: self.controls.available.append(args))
        self.summary = []
        FakeHeatmap.instances.append(self)

    def set_deconvolution_summary(self, result_map):
        self.summary.append(result_map)

    def show(self):
        self.events.append("show")
        self.visible = True

    def raise_(self):
        self.events.append("raise")

    def activateWindow(self):
        self.events.append("activate")

    def close(self):
        self.events.append("close")
        self.visible = False

    def isVisible(self):
        return self.visible


@pytest.fixture
def make(qtbot, monkeypatch):
    log = SimpleNamespace(errors=[], questions=[], answer=QMessageBox.StandardButton.Yes)

    class FakeBox:
        StandardButton = QMessageBox.StandardButton

        @staticmethod
        def question(*args):
            log.questions.append(args)

            return log.answer

    monkeypatch.setattr(module, "show_error_dialog", lambda parent, title, message: log.errors.append((title, message)))
    monkeypatch.setattr(module, "QProgressDialog", FakeProgress)
    monkeypatch.setattr(module, "QThread", FakeThread)
    monkeypatch.setattr(module, "CalibrationWorker", FakeCalibrationWorker)
    monkeypatch.setattr(module, "MultiPeakFittingWorker", FakeFitWorker)
    monkeypatch.setattr(module, "DataLoadingWorker", FakeLoadWorker)
    monkeypatch.setattr(module, "HeatmapWindow", FakeHeatmap)
    monkeypatch.setattr(module, "show_busy_dialog", lambda parent, text: FakeBusy(parent, text))
    monkeypatch.setattr(module, "QMessageBox", FakeBox)

    for fake in (FakeProgress, FakeThread, FakeCalibrationWorker, FakeFitWorker, FakeLoadWorker, FakeBusy, FakeHeatmap):
        fake.instances = []

    def build():
        window = MainWindow()
        qtbot.addWidget(window)
        window.log, window.import_calls, window.returns = log, [], dict(GETTERS)

        for name in IMPORT_METHODS:
            monkeypatch.setattr(window.import_panel, name, lambda *a, _n=name, **k: window.import_calls.append((_n, a, k)))

        for name in GETTERS:
            monkeypatch.setattr(window.import_panel, name, lambda _n=name: window.returns[_n], raising=False)

        return window

    return build


@pytest.fixture
def window(make):
    return make()


def spy(monkeypatch, target, name, calls=None):
    calls = [] if calls is None else calls
    monkeypatch.setattr(target, name, lambda *a, **k: calls.append((a, k)))

    return calls


def load_preview(window):
    window.preview_panel.set_dataset(metadata(), AXIS, make_spectra())


def activate_roi(window, start=120.0, end=180.0):
    window.spectral_roi.start, window.spectral_roi.end, window.spectral_roi.active = start, end, True


def import_args(window, name):
    return [args for call, args, _ in window.import_calls if call == name]


def status(window):
    return window.statusBar().currentMessage()


class TestManualPeak:
    def test_a_click_adds_the_nearest_sample_as_a_peak(self, window):
        load_preview(window)

        window.on_manual_peak_clicked(151.0)

        added = window.preview_panel.detected_peaks[0]
        assert (added.x_position, added.index, added.peak_id) == (150.0, 5, 1) and added.y_position == pytest.approx(float(window.preview_panel._median_spectrum[5]))
        assert added.manually_added is True and added.approved is True and added.prominence is None and added.raw_x_position == 150.0

    def test_the_peaks_are_kept_in_order_and_renumbered(self, window):
        load_preview(window)
        window.preview_panel.detected_peaks = [peak(1, 110.0), peak(2, 190.0)]

        window.on_manual_peak_clicked(150.0)

        assert [(item.x_position, item.peak_id) for item in window.preview_panel.detected_peaks] == [(110.0, 1), (150.0, 2), (190.0, 3)]

    def test_the_panel_and_status_are_updated(self, window):
        load_preview(window)

        window.on_manual_peak_clicked(150.0)

        peaks = window.preview_panel.detected_peaks
        assert import_args(window, "set_detected_peaks") == [(peaks,)] and import_args(window, "set_reference_peak_candidates") == [(peaks,)]
        assert import_args(window, "enable_calibration_controls") == [(True,)] and status(window) == "Added manual peak at 150."
        assert import_args(window, "set_workflow_status") == [("Import data to begin.",)]

    def test_without_data_the_click_is_rejected(self, window):
        with pytest.raises(ValueError, match="Load a valid dataset first."):
            window.on_manual_peak_clicked(150.0)


class TestTargetSelection:
    def test_choosing_a_target_updates_the_summary_and_status(self, window):
        window.on_target_peak_changed(3)

        assert status(window) == "Target peak selected: Peak 3. This target will be fitted across the map." and len(import_args(window, "set_workflow_status")) == 1

    def test_no_selected_id_means_no_target(self, window):
        window.preview_panel.detected_peaks = [peak(1, 150.0)]

        assert window._get_selected_target_peak() is None

    def test_the_selected_peak_is_found_by_id(self, window):
        window.preview_panel.detected_peaks = [peak(1, 110.0), peak(2, 150.0)]
        window.returns["get_selected_target_peak_id"] = 2

        assert window._get_selected_target_peak().x_position == 150.0

    def test_an_unknown_id_means_no_target(self, window):
        window.preview_panel.detected_peaks = [peak(1, 110.0)]
        window.returns["get_selected_target_peak_id"] = 7

        assert window._get_selected_target_peak() is None

    def test_the_target_position_is_returned(self, window):
        window.preview_panel.detected_peaks = [peak(1, 150.0)]
        window.returns["get_selected_target_peak_id"] = 1

        assert window._get_selected_target_position() == 150.0

    def test_a_missing_target_is_rejected(self, window):
        with pytest.raises(ValueError, match="No confirmed target peak is selected."):
            window._get_selected_target_position()

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_an_invalid_target_position_is_rejected(self, window, value):
        window.preview_panel.detected_peaks = [peak(1, value)]
        window.returns["get_selected_target_peak_id"] = 1

        with pytest.raises(ValueError, match="The selected target peak position is invalid."):
            window._get_selected_target_position()


class TestStrongestPeak:
    @pytest.fixture
    def detecting(self, window, monkeypatch):
        load_preview(window)
        activate_roi(window, 100.0, 200.0)
        window.detect_calls = []
        window.found = [peak(1, 130.0, prominence=1.0), peak(2, 170.0, prominence=5.0), peak(3, 150.0, prominence=None)]

        def detect(x_values, y_values, **kwargs):
            window.detect_calls.append((x_values, y_values, kwargs))

            return window.found

        monkeypatch.setattr(module, "detect_roi_peaks", detect)

        return window

    def test_the_most_prominent_peak_wins(self, detecting):
        assert detecting._find_strongest_roi_peak() == 170.0

    def test_peaks_without_prominence_rank_last(self, detecting):
        detecting.found = [peak(1, 130.0, prominence=None), peak(2, 150.0, prominence=0.1)]

        assert detecting._find_strongest_roi_peak() == 150.0

    def test_the_search_uses_a_one_percent_prominence_floor(self, detecting):
        x_roi, y_roi = detecting._get_current_roi_spectrum()

        detecting._find_strongest_roi_peak()

        _, _, kwargs = detecting.detect_calls[0]
        assert kwargs == {"minimum_prominence": pytest.approx(0.01 * (y_roi.max() - y_roi.min())), "minimum_distance_points": 1, "minimum_width_points": 1}

    def test_no_peak_is_an_error(self, detecting):
        detecting.found = []

        with pytest.raises(ValueError, match="No prominent peak was found in the active ROI. Detect peaks and select a target manually."):
            detecting._find_strongest_roi_peak()

    def test_a_selected_peak_is_preferred(self, detecting):
        detecting.preview_panel.detected_peaks = [peak(1, 140.0)]
        detecting.returns["get_selected_target_peak_id"] = 1

        assert detecting._resolve_target_position() == (140.0, f"Peak 1 {EM_DASH} 140") and detecting.detect_calls == []

    def test_without_a_selection_the_strongest_peak_is_used(self, detecting):
        assert detecting._resolve_target_position() == (170.0, f"Automatic strongest ROI peak {EM_DASH} 170")

    def test_an_invalid_selected_position_is_rejected(self, detecting):
        detecting.preview_panel.detected_peaks = [peak(1, float("nan"))]
        detecting.returns["get_selected_target_peak_id"] = 1

        with pytest.raises(ValueError, match="The selected target peak position is invalid."):
            detecting._resolve_target_position()


class TestWorkflowSummary:
    def summary(self, window):
        window.import_calls.clear()
        window._update_workflow_summary()

        return import_args(window, "set_workflow_status")[-1][0]

    def test_without_a_dataset_it_asks_for_an_import(self, window):
        assert self.summary(window) == "Import data to begin."

    def test_without_an_roi_the_target_is_unavailable(self, window):
        window.current_dataset = make_dataset()

        assert self.summary(window) == (
            "ROI: No active ROI<br>Target: Unavailable<br>Calibration: Raw relative axis<br>Model: Gaussian, Constant baseline<br>Ready to generate heat map."
        )

    def test_a_selected_target_is_named(self, window):
        window.current_dataset = make_dataset()
        activate_roi(window)
        window.preview_panel.detected_peaks = [peak(1, 150.0)]
        window.returns["get_selected_target_peak_id"] = 1

        assert self.summary(window) == (
            f"ROI: 120{EN_DASH}180<br>Target: Peak 1 {EM_DASH} 150<br>Calibration: Raw relative axis<br>Model: Gaussian, Constant baseline<br>"
            "Ready to generate heat map."
        )

    def test_without_a_selected_target_the_strongest_peak_is_promised(self, window):
        window.current_dataset = make_dataset()
        activate_roi(window)

        assert "Target: Automatic strongest ROI peak (resolved at generation)<br>" in self.summary(window)

    def test_a_calibrated_axis_is_reported(self, window):
        window.current_dataset = make_dataset()
        window.calibrated_dataset = object()

        assert "Calibration: Calibrated axis<br>" in self.summary(window)

    def test_the_model_and_baseline_come_from_the_panel(self, window):
        window.current_dataset = make_dataset()
        window.returns["get_selected_fit_model"] = "Lorentzian"
        window.returns["get_selected_baseline_type"] = "Linear"

        assert "Model: Lorentzian, Linear baseline<br>" in self.summary(window)


class TestCalibrationMessages:
    def test_the_method_is_reported(self, window):
        window.on_calibration_method_changed("Known reference within a range")

        assert status(window) == "Calibration method: Known reference within a range"

    def test_the_reference_candidate_is_reported(self, window):
        window.on_known_reference_changed(4)

        assert status(window) == "Reference candidate: Peak 4"

    def test_the_known_position_is_reported(self, window):
        window.on_known_reference_value_changed(520.7)

        assert status(window) == "Known reference position: 520.7"

    def test_the_interval_is_reported(self, window):
        window.on_reference_range_changed(100.0, 200.5)

        assert status(window) == "Reference interval: 100 to 200.5"


class TestApplyCalibration:
    def test_a_dataset_is_required(self, window):
        window.on_apply_calibration()

        assert window.log.errors == [("Calibration unavailable", "Load a complete dataset first.")] and FakeCalibrationWorker.instances == []

    def test_the_reference_interval_must_be_ordered(self, window):
        window.current_dataset = make_dataset()
        window.returns["get_selected_calibration_method"] = "Known reference within a range"
        window.returns["get_reference_range"] = (200.0, 100.0)

        window.on_apply_calibration()

        assert window.log.errors == [("Invalid reference interval", "Reference xmin must be less than reference xmax.")] and window.import_panel.isEnabled()

    def test_the_known_position_must_be_finite(self, window):
        window.current_dataset = make_dataset()
        window.returns["get_selected_calibration_method"] = "Known reference within a range"
        window.returns["get_known_reference_position"] = float("nan")

        window.on_apply_calibration()

        assert window.log.errors == [("Known position required", "Enter a finite known reference position.")] and FakeCalibrationWorker.instances == []

    def test_the_calibration_runs_in_a_worker_thread(self, window):
        dataset = make_dataset()
        window.current_dataset = dataset

        window.on_apply_calibration()

        busy, worker, thread = FakeBusy.instances[0], FakeCalibrationWorker.instances[0], FakeThread.instances[0]
        assert not window.import_panel.isEnabled() and busy.args == (window, "Calibrating every pixel...") and busy.events == ["show"] and window.calibration_progress is busy
        assert worker.args == (dataset, "None / Raw relative axis", {
            "reference_peak": None, "known_reference_position": None, "reference_minimum": None, "reference_maximum": None,
        })
        assert worker.moved_to is thread and thread.events == ["start"] and window._threads == [thread]

    def test_a_known_reference_range_is_passed_on(self, window):
        window.current_dataset = make_dataset()
        window.returns["get_selected_calibration_method"] = "Known reference within a range"
        window.returns["get_reference_range"] = (500.0, 540.0)

        window.on_apply_calibration()

        assert FakeCalibrationWorker.instances[0].args[2] == {
            "reference_peak": None, "known_reference_position": 520.0, "reference_minimum": 500.0, "reference_maximum": 540.0,
        }

    def test_the_worker_signals_reach_the_handlers(self, window, monkeypatch):
        completed, failed = [], []
        monkeypatch.setattr(window, "_on_calibration_completed", lambda *args: completed.append(args))
        monkeypatch.setattr(window, "_on_calibration_failed", failed.append)
        window.current_dataset = make_dataset()
        window.on_apply_calibration()
        worker, thread = FakeCalibrationWorker.instances[0], FakeThread.instances[0]

        thread.started.emit()
        worker.completed.emit("result", "calibrated")
        worker.failed.emit("boom")
        thread.finished.emit()

        assert worker.events == ["run", "deleteLater"] and completed == [("result", "calibrated")] and failed == ["boom"]
        assert thread.events == ["start", "quit", "quit", "deleteLater"]

    def test_the_busy_dialog_is_closed_and_the_panel_restored(self, window):
        busy = FakeBusy(window, "x")
        window.calibration_progress = busy
        window.import_panel.setEnabled(False)

        window._close_calibration_progress()

        assert busy.events == ["close", "deleteLater"] and window.calibration_progress is None and window.import_panel.isEnabled()

    def test_a_failure_is_reported(self, window):
        busy = FakeBusy(window, "x")
        window.calibration_progress = busy

        window._on_calibration_failed("no peaks")

        assert window.log.errors == [("Calibration failed", "no peaks")] and busy.events == ["close", "deleteLater"]

    def test_a_finished_calibration_updates_the_preview(self, window, monkeypatch):
        window.current_dataset = make_dataset()
        window.calibration_progress = None
        applied = spy(monkeypatch, window.preview_panel, "apply_axis_calibration")
        outcome = SimpleNamespace(status=np.array([["valid", "valid", "failed"], ["valid", "valid", "failed"]], dtype=object))

        window._on_calibration_completed(outcome, "calibrated dataset")

        assert window.calibration_result is outcome and window.calibrated_dataset == "calibrated dataset"
        assert applied == [((outcome,), {"selected_reference_peak_id": None, "known_reference_position": None})]
        assert import_args(window, "set_detected_peaks") == [(window.preview_panel.detected_peaks,)]
        assert import_args(window, "set_workflow_status")[-1] == ("Calibration complete. Select a target or generate using the strongest ROI peak.",)
        assert status(window) == "Calibration applied to the full dataset: 4/6 pixels valid. Preview and peak positions updated; zoom preserved."

    def test_clearing_the_calibration_restores_the_raw_axis(self, window, monkeypatch):
        window.calibration_result, window.calibrated_dataset = "old", "old"
        undone = spy(monkeypatch, window.preview_panel, "undo_axis_calibration")

        window.on_clear_calibration()

        assert window.calibration_result is None and window.calibrated_dataset is None and len(undone) == 1
        assert import_args(window, "set_detected_peaks") == [(window.preview_panel.detected_peaks,)]
        assert import_args(window, "set_workflow_status")[-1] == ("Calibration cleared. Select a target or generate using the strongest ROI peak.",)
        assert status(window) == "Calibration cleared; preview and peak positions restored to raw axis. Zoom preserved."


class TestGenerateClick:
    @pytest.fixture
    def ready(self, window):
        window.import_panel.file_paths = {"header": "h.txt", "x": "x.txt", "y": "y.txt"}

        return window

    def test_missing_files_do_nothing(self, window):
        window.import_panel.file_paths = {"header": "h.txt", "x": None, "y": "y.txt"}

        window.on_generate_heatmap_clicked()

        assert FakeProgress.instances == [] and window.import_panel.isEnabled()

    def test_a_loaded_dataset_goes_straight_to_fitting(self, ready, monkeypatch):
        started = spy(monkeypatch, ready, "_start_fitting")
        dataset = make_dataset()
        ready.current_dataset = dataset

        ready.on_generate_heatmap_clicked()

        progress = FakeProgress.instances[0]
        assert not ready.import_panel.isEnabled() and ready.progress_dialog is progress and progress.init_args == ("Preparing fit...", "Cancel", 0, 100, ready)
        assert progress.title == "Generating heat map" and progress.auto_close is False and progress.events == ["show"] and started == [((dataset,), {})]

    def test_without_a_dataset_a_loading_thread_is_started(self, ready):
        ready.on_generate_heatmap_clicked()

        thread, worker = FakeThread.instances[0], FakeLoadWorker.instances[0]
        assert worker.args == ("h.txt", "x.txt", "y.txt") and thread.events == ["start"] and ready._threads == [thread]

    def test_the_loading_worker_runs_in_its_thread(self, ready):
        ready.on_generate_heatmap_clicked()

        assert FakeLoadWorker.instances[0].moved_to is FakeThread.instances[0]

    def test_starting_the_thread_runs_the_loading_worker(self, ready, monkeypatch):
        calls = []
        monkeypatch.setattr(FakeLoadWorker, "run", lambda self: calls.append("run"))
        ready.on_generate_heatmap_clicked()

        FakeThread.instances[0].started.emit()

        assert calls == ["run"]

    def test_a_loaded_dataset_starts_the_fitting(self, ready, monkeypatch):
        started = []
        monkeypatch.setattr(ready, "_start_fitting", lambda dataset: started.append(dataset))
        ready.on_generate_heatmap_clicked()

        FakeLoadWorker.instances[0].completed.emit("the dataset")

        assert started == ["the dataset"] and "quit" in FakeThread.instances[0].events

    def test_a_loading_failure_is_reported_and_closes_the_progress(self, ready):
        ready.on_generate_heatmap_clicked()
        progress = ready.progress_dialog

        FakeLoadWorker.instances[0].failed.emit("unreadable")

        assert ready.log.errors == [("Data loading failed", "unreadable")] and progress.events[-2:] == ["close", "deleteLater"]
        assert ready.progress_dialog is None and ready.import_panel.isEnabled() and "quit" in FakeThread.instances[0].events

    def test_the_thread_is_cleaned_up_when_it_finishes(self, ready):
        ready.on_generate_heatmap_clicked()

        FakeThread.instances[0].finished.emit()

        assert "deleteLater" in FakeThread.instances[0].events

    def test_a_loading_failure_is_reported(self, window):
        progress = FakeProgress()
        window.progress_dialog = progress

        window._on_data_loading_failed("unreadable")

        assert window.log.errors == [("Data loading failed", "unreadable")] and progress.events == ["close", "deleteLater"] and window.progress_dialog is None


class TestFitSettings:
    def test_the_roi_bounds_are_returned_as_floats(self, window):
        activate_roi(window, 180, 120)

        assert window._get_active_roi_bounds() == (120.0, 180.0)

    def test_an_roi_is_required(self, window):
        with pytest.raises(ValueError, match="Select and show an ROI before generating a heat map."):
            window._get_active_roi_bounds()

    def test_non_finite_bounds_are_rejected(self, window):
        activate_roi(window, float("nan"), 150.0)

        with pytest.raises(ValueError, match="The selected ROI bounds are invalid."):
            window._get_active_roi_bounds()

    def test_a_zero_width_roi_is_rejected(self, window):
        activate_roi(window, 150.0, 150.0)

        with pytest.raises(ValueError, match="The selected ROI must have a non-zero width."):
            window._get_active_roi_bounds()

    def test_the_settings_describe_one_target_over_the_roi(self, window):
        activate_roi(window)

        assert window._build_fit_settings(target_position=150.0) == {
            "baseline_type": "Constant", "require_valid_calibration": False, "fast_mode": True, "maximum_fev": 4000, "local_window_multiplier": 3.0,
            "minimum_r_squared": 0.85, "minimum_peak_prominence_ratio": 0.05, "minimum_peak_width_points": 1.5, "minimum_local_fit_points": 9,
            "store_fitted_curves": True, "return_fitted_curve": True, "roi_minimum": 120.0, "roi_maximum": 180.0, "target_peak_position": 150.0,
        }

    def test_a_calibrated_dataset_requires_valid_calibration(self, window):
        activate_roi(window)
        window.calibrated_dataset = object()

        assert window._build_fit_settings(target_position=150.0)["require_valid_calibration"] is True

    def test_without_a_target_the_selected_peak_is_resolved(self, window):
        activate_roi(window)
        window.preview_panel.detected_peaks = [peak(1, 140.0)]
        window.returns["get_selected_target_peak_id"] = 1

        assert window._build_fit_settings()["target_peak_position"] == 140.0

    def test_the_settings_need_an_roi(self, window):
        with pytest.raises(ValueError):
            window._build_fit_settings(target_position=150.0)

    def test_the_target_label_is_shown_while_fitting(self, window):
        window.preview_panel.detected_peaks = [peak(1, 150.0)]
        window.returns["get_selected_target_peak_id"] = 1
        window.progress_dialog = FakeProgress()

        assert window._get_target_peak_positions() == [150.0]
        assert window.progress_dialog.labels == [f"Fitting target: Peak 1 {EM_DASH} 150"] and status(window) == f"Fitting target: Peak 1 {EM_DASH} 150"


class TestStartFitting:
    @pytest.fixture
    def fitting(self, window, monkeypatch):
        activate_roi(window)
        window.preview_panel.detected_peaks = [peak(1, 150.0)]
        window.returns["get_selected_target_peak_id"] = 1
        window.progress_dialog = FakeProgress()
        window.handled = {}

        for name in ("on_fit_progress_changed", "on_fit_completed", "_on_fitting_failed", "on_fit_cancelled"):
            window.handled[name] = []
            monkeypatch.setattr(window, name, lambda *args, _n=name: window.handled[_n].append(args))

        return window

    def test_the_target_is_fitted_in_a_worker_thread(self, fitting):
        dataset = make_dataset()

        fitting._start_fitting(dataset)

        worker, thread = FakeFitWorker.instances[0], FakeThread.instances[0]
        assert fitting.current_dataset is dataset and worker.args[0] is dataset and worker.args[1] == "Gaussian" and worker.args[2] == [150.0]
        assert worker.args[3]["target_peak_position"] == 150.0 and fitting._last_fit_settings == worker.args[3] and fitting._last_fit_settings is not worker.args[3]
        assert worker.moved_to is thread and thread.events == ["start"] and fitting._threads == [thread]
        assert fitting.progress_dialog.labels[-1] == "Preparing fit using the raw relative axis..."

    def test_a_calibrated_dataset_is_fitted_instead(self, fitting):
        calibrated = object()
        fitting.calibrated_dataset = calibrated

        fitting._start_fitting(make_dataset())

        assert FakeFitWorker.instances[0].args[0] is calibrated and fitting.progress_dialog.labels[-1] == "Preparing fit using the calibrated axis..."
        assert FakeFitWorker.instances[0].args[3]["require_valid_calibration"] is True

    def test_the_worker_signals_reach_the_handlers(self, fitting):
        fitting._start_fitting(make_dataset())
        worker, thread = FakeFitWorker.instances[0], FakeThread.instances[0]

        thread.started.emit()
        worker.progress_changed.emit(3, 10)
        worker.status_changed.emit("Fitting row 3")
        worker.completed.emit("maps")
        worker.failed.emit("boom")
        worker.cancelled.emit()
        thread.finished.emit()

        assert worker.events == ["run", "deleteLater"] and fitting.handled["on_fit_progress_changed"] == [(3, 10)] and fitting.progress_dialog.labels[-1] == "Fitting row 3"
        assert fitting.handled["on_fit_completed"] == [("maps",)] and fitting.handled["_on_fitting_failed"] == [("boom",)] and fitting.handled["on_fit_cancelled"] == [()]
        assert thread.events == ["start", "quit", "quit", "quit", "deleteLater"]

    def test_cancelling_the_progress_dialog_cancels_the_worker(self, fitting):
        fitting._start_fitting(make_dataset())

        fitting.progress_dialog.canceled.emit()

        assert FakeFitWorker.instances[0].events == ["cancel"]

    def test_a_missing_roi_stops_the_fit_and_is_reported(self, fitting):
        fitting.spectral_roi.clear()
        progress = fitting.progress_dialog

        fitting._start_fitting(make_dataset())

        assert fitting.log.errors == [("Heat-map generation unavailable", "Select and show an ROI before generating a heat map.")]
        assert FakeFitWorker.instances == [] and progress.events == ["close", "deleteLater"] and fitting.progress_dialog is None


class TestFitProgress:
    def test_progress_is_forwarded(self, window):
        window.progress_dialog = FakeProgress()

        window.on_fit_progress_changed(4, 20)

        assert window.progress_dialog.maximum == 20 and window.progress_dialog.value == 4

    @pytest.mark.parametrize("dialog, total", [(None, 20), ("dialog", 0)])
    def test_nothing_happens_without_a_dialog_or_total(self, window, dialog, total):
        window.progress_dialog = FakeProgress() if dialog else None

        window.on_fit_progress_changed(4, total)

        assert window.progress_dialog is None or window.progress_dialog.value is None

    def test_a_fitting_failure_is_reported(self, window):
        progress = FakeProgress()
        window.progress_dialog = progress

        window._on_fitting_failed("diverged")

        assert window.log.errors == [("Fitting failed", "diverged")] and progress.events == ["close", "deleteLater"]

    def test_cancelling_restores_the_import_panel(self, window):
        window.progress_dialog = FakeProgress()
        window.import_panel.setEnabled(False)

        window.on_fit_cancelled()

        assert window.progress_dialog is None and window.import_panel.isEnabled() and import_args(window, "update_generate_button_state") == [()]


class TestFitCompleted:
    @pytest.fixture
    def finished(self, window):
        window.current_dataset = make_dataset()
        window.progress_dialog = FakeProgress()

        return window

    def test_a_single_map_opens_the_heat_map(self, finished):
        maps = result_map()
        progress = finished.progress_dialog

        finished.on_fit_completed(maps)

        heatmap = FakeHeatmap.instances[0]
        dataset = heatmap.dataset
        assert isinstance(dataset, ApplicationDataset) and finished.heatmap_window is heatmap and heatmap.parent_window is finished and heatmap.events == ["show"]
        assert dataset.spectral_dataset is finished.current_dataset and dataset.fit_result_map is maps and dataset.fit_model_name == "Gaussian"
        assert dataset.peak_result_maps == [maps] and dataset.peak_labels == ["Peak 1"] and dataset.is_calibrated is False and dataset.calibrated_dataset is None
        assert dataset.source_files == {"x": "x.txt"} and heatmap.controls.available == [(1,)] and progress.events == ["close", "deleteLater"]

    def test_a_list_of_maps_gets_one_label_each(self, finished):
        finished.on_fit_completed([result_map(), result_map()])

        dataset = FakeHeatmap.instances[0].dataset
        assert dataset.peak_labels == ["Peak 1", "Peak 2"] and FakeHeatmap.instances[0].controls.available == [(2,)]

    def test_the_settings_of_the_last_run_are_stored(self, finished):
        finished._last_fit_settings = {"baseline_type": "Linear", "target_peak_position": 150.0}

        finished.on_fit_completed(result_map())

        settings = FakeHeatmap.instances[0].dataset.fit_settings
        assert settings == {"baseline_type": "Linear", "target_peak_position": 150.0}

    def test_default_settings_are_used_without_a_previous_run(self, finished):
        finished.on_fit_completed(result_map())

        settings = FakeHeatmap.instances[0].dataset.fit_settings
        assert settings["baseline_type"] == "Constant" and settings["store_fitted_curves"] is True and settings["minimum_local_fit_points"] == 9

    def test_calibration_is_recorded(self, finished):
        finished.calibrated_dataset = "calibrated"

        finished.on_fit_completed(result_map())

        dataset = FakeHeatmap.instances[0].dataset
        assert dataset.is_calibrated is True and dataset.calibrated_dataset == "calibrated"

    def test_an_empty_result_is_reported(self, finished):
        finished.on_fit_completed([])

        assert finished.log.errors == [("No fitting results", "The fitting process returned no result maps.")] and FakeHeatmap.instances == []

    def test_a_result_without_valid_pixels_is_reported(self, finished):
        finished.on_fit_completed(result_map(valid=0))

        assert finished.log.errors == [("No valid fitted peaks", "No pixel produced a valid fit.")] and FakeHeatmap.instances == []


class TestDeconvolutionCompleted:
    @pytest.fixture
    def decon(self, window):
        window.current_dataset = make_dataset()

        return window

    def test_an_empty_result_is_reported(self, decon):
        decon.on_deconvolution_completed([], [])

        assert decon.log.errors == [("No deconvolution results", "The deconvolution process returned no result maps.")]

    def test_a_result_without_valid_pixels_is_reported(self, decon):
        decon.on_deconvolution_completed([result_map(valid=0)], ["A"])

        assert decon.log.errors == [("No valid fitted components", "No pixel produced a valid deconvolution fit.")] and FakeHeatmap.instances == []

    def test_the_heat_map_gets_every_component(self, decon):
        maps = [result_map(), result_map()]

        decon.on_deconvolution_completed(maps, ["A", "B"])

        heatmap = FakeHeatmap.instances[0]
        dataset = heatmap.dataset
        assert dataset.fit_model_name == "Deconvolution" and dataset.peak_result_maps == maps and dataset.peak_labels == ["A", "B"] and dataset.fit_result_map is maps[0]
        assert dataset.fit_settings == {"baseline_type": "Constant", "roi_minimum": 100.0, "roi_maximum": 200.0}
        assert heatmap.controls.available == [(2, ["A", "B"])] and heatmap.summary == [maps[0]] and heatmap.events == ["show", "raise", "activate"]

    def test_the_baseline_mode_is_passed_on(self, decon):
        decon.on_deconvolution_completed([result_map(baseline="Linear")], ["A"])

        assert FakeHeatmap.instances[0].dataset.fit_settings["baseline_type"] == "Linear"

    def test_a_fit_range_without_finite_values_is_unknown(self, decon):
        decon.on_deconvolution_completed([result_map(minimum=(np.nan, np.nan), maximum=(np.nan, np.nan))], ["A"])

        settings = FakeHeatmap.instances[0].dataset.fit_settings
        assert settings["roi_minimum"] is None and settings["roi_maximum"] is None

    def test_calibration_is_recorded(self, decon):
        decon.calibrated_dataset = "calibrated"

        decon.on_deconvolution_completed([result_map()], ["A"])

        dataset = FakeHeatmap.instances[0].dataset
        assert dataset.is_calibrated is True and dataset.calibrated_dataset == "calibrated"

    def test_an_open_heat_map_is_closed_first(self, decon):
        old = FakeHeatmap(None, None)
        old.visible = True
        decon.heatmap_window = old

        decon.on_deconvolution_completed([result_map()], ["A"])

        assert "close" in old.events and decon.heatmap_window is FakeHeatmap.instances[-1] and decon.heatmap_window is not old and decon.log.questions == []

    def test_a_partial_result_asks_before_replacing_a_complete_heat_map(self, decon):
        old = FakeHeatmap(None, None)
        old.visible = True
        decon.heatmap_window = old

        decon.on_deconvolution_completed([result_map(partial=True)], ["A"])

        args = decon.log.questions[0]
        assert args[0] is decon and args[1] == "Partial deconvolution result" and "Replace the complete heatmap?" in args[2]
        assert args[4] == QMessageBox.StandardButton.No and decon.heatmap_window is not old

    def test_declining_keeps_the_complete_heat_map(self, decon):
        decon.log.answer = QMessageBox.StandardButton.No
        old = FakeHeatmap(None, None)
        old.visible = True
        decon.heatmap_window = old

        decon.on_deconvolution_completed([result_map(partial=True)], ["A"])

        assert decon.heatmap_window is old and old.events == [] and status(decon) == "Partial deconvolution result discarded." and len(FakeHeatmap.instances) == 1

    def test_a_partial_result_without_an_open_heat_map_needs_no_question(self, decon):
        decon.on_deconvolution_completed([result_map(partial=True)], ["A"])

        assert decon.log.questions == [] and len(FakeHeatmap.instances) == 1
