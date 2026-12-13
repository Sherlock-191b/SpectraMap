# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The main window, first part: wiring, deconvolution launch, file detection, validation, ROI and peak callbacks."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QSplitter

from spectramap.core.data_models import HeaderMetadata, SpectralDataset
from spectramap.core.two_d_data_models import SpectralPeakCandidate, SpectralROI
from spectramap.gui import deconvolution_window as deconvolution_module
from spectramap.gui import main_window as module
from spectramap.gui.main_window import MainWindow

pytestmark = pytest.mark.gui

AXIS = np.linspace(100.0, 200.0, 11)

IMPORT_METHODS = [
    "update_file_status", "update_generate_button_state", "update_validation_summary", "set_header_information", "enable_roi_controls",
    "disable_roi_controls", "enable_peak_detection", "enable_calibration_controls", "set_detected_peaks", "set_reference_peak_candidates",
    "set_roi_limits", "set_roi_active", "set_workflow_status", "reset_roi_defaults",
]


def metadata(size_x=3, size_y=2):
    return HeaderMetadata(
        size_x=size_x, size_y=size_y, size_graph=11, scan_width=3.0, scan_height=2.0, scan_origin_x=0.0, scan_origin_y=0.0, scan_origin_z=0.0,
        scan_unit="um", x_axis_unit="cm-1", data_unit="counts",
    )


def make_spectra():
    spectra = np.arange(2 * 3 * 11, dtype=float).reshape(2, 3, 11)
    spectra[0, 0, :] += 1000.0

    return spectra


def peak(peak_id, x, approved=True):
    return SpectralPeakCandidate(peak_id=peak_id, index=0, x_position=x, y_position=1.0, approved=approved)


class FakeProgress:
    instances = []

    def __init__(self, text, cancel_text, minimum, maximum, parent):
        self.init_args = (text, cancel_text, minimum, maximum, parent)
        self.settings = {}
        self.events = []
        FakeProgress.instances.append(self)

    def setWindowTitle(self, title):
        self.settings["title"] = title

    def setWindowModality(self, modality):
        self.settings["modality"] = modality

    def setCancelButton(self, button):
        self.settings["cancel"] = button

    def setMinimumDuration(self, value):
        self.settings["duration"] = value

    def setAutoClose(self, value):
        self.settings["auto_close"] = value

    def setAutoReset(self, value):
        self.settings["auto_reset"] = value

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


class FakeWorker(QObject):
    completed = Signal(object)
    failed = Signal(str)
    instances = []

    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.events = []
        self.moved_to = None
        FakeWorker.instances.append(self)

    def moveToThread(self, thread):
        self.moved_to = thread

    def run(self):
        self.events.append("run")

    def deleteLater(self):
        self.events.append("deleteLater")


class FakeDeconvolution(QObject):
    heatmap_requested = Signal(object)
    instances = []

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.events = []
        FakeDeconvolution.instances.append(self)

    def show(self):
        self.events.append("show")

    def raise_(self):
        self.events.append("raise")

    def activateWindow(self):
        self.events.append("activate")


@pytest.fixture
def make(qtbot, monkeypatch):
    errors = []
    monkeypatch.setattr(module, "show_error_dialog", lambda parent, title, message: errors.append((title, message)))
    monkeypatch.setattr(module, "QProgressDialog", FakeProgress)
    monkeypatch.setattr(module, "QThread", FakeThread)
    monkeypatch.setattr(module, "FileDetectionWorker", FakeWorker)
    monkeypatch.setattr(deconvolution_module, "DeconvolutionWindow", FakeDeconvolution)

    for fake in (FakeProgress, FakeThread, FakeWorker, FakeDeconvolution):
        fake.instances = []

    def build():
        window = MainWindow()
        qtbot.addWidget(window)
        window.errors = errors
        window.import_calls = []

        for name in IMPORT_METHODS:
            monkeypatch.setattr(window.import_panel, name, lambda *a, _n=name, **k: window.import_calls.append((_n, a, k)))

        window.summaries = []
        monkeypatch.setattr(window, "_update_workflow_summary", lambda: window.summaries.append(True))

        return window

    return build


@pytest.fixture
def window(make):
    return make()


def spy(monkeypatch, target, name, calls=None, result=None):
    calls = [] if calls is None else calls
    monkeypatch.setattr(target, name, lambda *a, **k: (calls.append((a, k)), result)[1])

    return calls


def load_preview(window):
    window.preview_panel.set_dataset(metadata(), AXIS, make_spectra())


def activate_roi(window, start=100.0, end=200.0):
    window.spectral_roi.start, window.spectral_roi.end, window.spectral_roi.active = start, end, True


def import_names(window):
    return [name for name, _, _ in window.import_calls]


def import_args(window, name):
    return [args for call, args, _ in window.import_calls if call == name]


def status(window):
    return window.statusBar().currentMessage()


class TestConstruction:
    def test_the_initial_state(self, window):
        assert window.windowTitle() == "SpectraMap: 2D Map Plotter"
        assert window.current_dataset is None and window.calibrated_dataset is None and window.current_validation_report is None
        assert window.heatmap_window is None and window.deconvolution_window is None and window.calibration_result is None
        assert isinstance(window.spectral_roi, SpectralROI) and window.spectral_roi.active is False
        assert window._threads == [] and window.progress_dialog is None and window.auto_detection_progress is None

    def test_the_panels_sit_in_a_splitter(self, window):
        splitter = window.centralWidget().findChild(QSplitter)

        assert splitter.widget(0) is window.import_panel and splitter.widget(1) is window.preview_panel
        assert splitter.orientation() == Qt.Orientation.Horizontal and splitter.childrenCollapsible() is False
        assert splitter.count() == 2


HANDLERS = [
    "open_deconvolution_window", "start_auto_detection", "on_manual_file_changed", "on_generate_heatmap_clicked", "on_representative_mode_changed",
    "on_representative_pixel_selected", "on_roi_show_requested", "on_roi_undo_requested", "on_preview_roi_changed", "on_preview_roi_cleared",
    "on_peak_detection_requested", "on_peak_clear_requested", "on_peak_remove_requested", "on_peak_approval_changed", "on_peak_manual_add_requested",
    "on_manual_peak_clicked",
]


class TestWiring:
    @pytest.fixture
    def wired(self, qtbot, monkeypatch):
        received = []

        for name in HANDLERS:
            monkeypatch.setattr(MainWindow, name, lambda self, *args, _n=name: received.append((_n, args)))

        window = MainWindow()
        qtbot.addWidget(window)
        window.received = received

        return window

    @pytest.mark.parametrize("panel, signal, args, handler", [
        ("import_panel", "deconvolution_requested", (), "open_deconvolution_window"),
        ("import_panel", "auto_detection_requested", ("folder",), "start_auto_detection"),
        ("import_panel", "files_changed", (), "on_manual_file_changed"),
        ("import_panel", "generate_requested", (), "on_generate_heatmap_clicked"),
        ("import_panel", "roi_show_requested", (1.0, 2.0), "on_roi_show_requested"),
        ("import_panel", "roi_undo_requested", (), "on_roi_undo_requested"),
        ("import_panel", "peak_detection_requested", ({"a": 1},), "on_peak_detection_requested"),
        ("import_panel", "peak_clear_requested", (), "on_peak_clear_requested"),
        ("import_panel", "peak_remove_requested", (3,), "on_peak_remove_requested"),
        ("import_panel", "peak_approval_changed", (2, True), "on_peak_approval_changed"),
        ("import_panel", "peak_manual_add_requested", (), "on_peak_manual_add_requested"),
        ("preview_panel", "representative_mode_changed", ("mean",), "on_representative_mode_changed"),
        ("preview_panel", "pixel_selected", (1, 2), "on_representative_pixel_selected"),
        ("preview_panel", "roi_changed", (1.0, 2.0), "on_preview_roi_changed"),
        ("preview_panel", "roi_cleared", (), "on_preview_roi_cleared"),
        ("preview_panel", "peak_clicked", (5.0,), "on_manual_peak_clicked"),
    ])
    def test_each_panel_signal_reaches_its_handler(self, wired, panel, signal, args, handler):
        getattr(getattr(wired, panel), signal).emit(*args)

        assert (handler, args) in wired.received

    def test_the_import_panel_drives_the_preview_mode(self, wired):
        wired.import_panel.representative_mode_changed.emit("mean")

        assert wired.preview_panel.representative_mode == "mean"


class TestDeconvolutionLaunch:
    def test_it_needs_a_dataset(self, window):
        window.open_deconvolution_window()

        assert window.errors == [("Deconvolution unavailable", "Import and validate a dataset first.")] and FakeDeconvolution.instances == []

    def test_it_needs_a_preview(self, window):
        window.current_dataset = object()

        window.open_deconvolution_window()

        assert window.errors == [("Deconvolution unavailable", "Import and validate a dataset first.")]

    def test_it_needs_a_representative_spectrum(self, window):
        window.current_dataset = object()
        load_preview(window)
        window.preview_panel.representative_mode = "selected_pixel"
        window.preview_panel.selected_pixel = None

        window.open_deconvolution_window()

        assert window.errors == [("Deconvolution unavailable", "Select a representative spectrum first.")] and FakeDeconvolution.instances == []

    def test_the_editor_gets_the_active_spectrum(self, window):
        dataset = object()
        window.current_dataset = dataset
        load_preview(window)

        window.open_deconvolution_window()

        editor = FakeDeconvolution.instances[0]
        kwargs = editor.kwargs
        assert window.deconvolution_window is editor and kwargs["spectral_dataset"] is dataset and kwargs["calibrated_dataset"] is None
        assert kwargs["is_calibrated"] is False and kwargs["spectral_axis"] is window.preview_panel.current_spectral_axis
        assert np.array_equal(kwargs["spectrum"], window.preview_panel._median_spectrum) and kwargs["roi_start"] is None and kwargs["roi_end"] is None
        assert kwargs["axis_is_calibrated"] is False and kwargs["parent"] is window and editor.events == ["show", "raise", "activate"]

    def test_a_visible_roi_is_passed_on(self, window):
        window.current_dataset = object()
        load_preview(window)
        window.preview_panel.roi_start, window.preview_panel.roi_end, window.preview_panel.roi_visible = 120.0, 160.0, True

        window.open_deconvolution_window()

        assert FakeDeconvolution.instances[0].kwargs["roi_start"] == 120.0 and FakeDeconvolution.instances[0].kwargs["roi_end"] == 160.0

    def test_a_hidden_roi_is_not_passed_on(self, window):
        window.current_dataset = object()
        load_preview(window)
        window.preview_panel.roi_start, window.preview_panel.roi_end, window.preview_panel.roi_visible = 120.0, 160.0, False

        window.open_deconvolution_window()

        assert FakeDeconvolution.instances[0].kwargs["roi_start"] is None

    def test_calibration_state_is_passed_on(self, window):
        window.current_dataset = object()
        window.calibrated_dataset = "calibrated"
        load_preview(window)
        window.preview_panel.axis_is_calibrated = True

        window.open_deconvolution_window()

        kwargs = FakeDeconvolution.instances[0].kwargs
        assert kwargs["calibrated_dataset"] == "calibrated" and kwargs["is_calibrated"] is True and kwargs["axis_is_calibrated"] is True

    def test_the_heatmap_request_reaches_the_main_window(self, window, monkeypatch):
        received = []
        monkeypatch.setattr(window, "on_deconvolution_completed", received.append)
        window.current_dataset = object()
        load_preview(window)
        window.open_deconvolution_window()

        FakeDeconvolution.instances[0].heatmap_requested.emit("payload")

        assert received == ["payload"]


class TestProgressHandling:
    def test_the_generation_progress_is_closed(self, window):
        progress = FakeProgress("", "", 0, 0, window)
        window.progress_dialog = progress
        window.import_panel.setEnabled(False)

        window._close_generation_progress()

        assert progress.events == ["close", "deleteLater"] and window.progress_dialog is None and window.import_panel.isEnabled()

    def test_closing_without_generation_progress_still_enables_the_panel(self, window):
        window.import_panel.setEnabled(False)

        window._close_generation_progress()

        assert window.import_panel.isEnabled()

    def test_the_detection_progress_is_closed(self, window):
        progress = FakeProgress("", "", 0, 0, window)
        window.auto_detection_progress = progress
        window.import_panel.setEnabled(False)

        window._close_auto_detection_progress()

        assert progress.events == ["close", "deleteLater"] and window.auto_detection_progress is None and window.import_panel.isEnabled()

    def test_closing_without_detection_progress_still_enables_the_panel(self, window):
        window.import_panel.setEnabled(False)

        window._close_auto_detection_progress()

        assert window.import_panel.isEnabled()


class TestAutoDetection:
    @pytest.fixture
    def started(self, window, monkeypatch):
        window.completed_calls = []
        monkeypatch.setattr(window, "on_auto_detection_completed", window.completed_calls.append)
        window.start_auto_detection("C:/data")

        return window

    def test_the_panel_is_locked_and_progress_shown(self, started):
        progress = FakeProgress.instances[0]

        assert not started.import_panel.isEnabled() and started.auto_detection_progress is progress
        assert progress.init_args == ("Uploading data from folder...", "", 0, 0, started)
        assert progress.settings == {
            "title": "Auto Upload", "modality": Qt.WindowModality.WindowModal, "cancel": None, "duration": 0, "auto_close": False, "auto_reset": False,
        } and progress.events == ["show"]

    def test_the_worker_runs_in_its_own_thread(self, started):
        thread, worker = FakeThread.instances[0], FakeWorker.instances[0]

        assert worker.folder == "C:/data" and worker.moved_to is thread and thread.events == ["start"] and started._threads == [thread]
        assert started._detection_thread is thread and started._detection_worker is worker

    def test_starting_the_thread_runs_the_worker(self, started):
        FakeThread.instances[0].started.emit()

        assert FakeWorker.instances[0].events == ["run"]

    def test_a_result_updates_the_files_and_stops_the_thread(self, started):
        progress = FakeProgress.instances[0]

        FakeWorker.instances[0].completed.emit("result")

        assert started.completed_calls == ["result"] and progress.events == ["show", "close", "deleteLater"] and started.import_panel.isEnabled()
        assert FakeThread.instances[0].events == ["start", "quit"]

    def test_a_failure_is_reported_and_stops_the_thread(self, started):
        progress = FakeProgress.instances[0]

        FakeWorker.instances[0].failed.emit("no files")

        assert started.errors == [("File detection failed", "no files")] and progress.events == ["show", "close", "deleteLater"]
        assert FakeThread.instances[0].events == ["start", "quit"] and started.import_panel.isEnabled()

    def test_a_finished_thread_cleans_up(self, started):
        FakeThread.instances[0].finished.emit()

        assert FakeWorker.instances[0].events == ["deleteLater"] and FakeThread.instances[0].events == ["start", "deleteLater"]


class TestDetectionResult:
    def paths(self, window):
        window.import_panel.file_paths = {"header": None, "x": None, "y": None}

        return window.import_panel.file_paths

    def result(self, header="h.txt", x="x.txt", y="y.txt", warnings=()):
        return SimpleNamespace(header_path=header, x_path=x, y_path=y, warnings=list(warnings))

    def test_found_files_are_stored_and_marked_valid(self, window, monkeypatch):
        paths = self.paths(window)
        spy(monkeypatch, window, "on_manual_file_changed")

        window.on_auto_detection_completed(self.result())

        assert paths == {"header": "h.txt", "x": "x.txt", "y": "y.txt"}
        assert import_args(window, "update_file_status") == [("header", "Valid", "h.txt"), ("x", "Valid", "x.txt"), ("y", "Valid", "y.txt")]

    def test_missing_files_are_skipped(self, window, monkeypatch):
        paths = self.paths(window)
        loads = spy(monkeypatch, window, "on_manual_file_changed")

        window.on_auto_detection_completed(self.result(x=None))

        assert paths == {"header": "h.txt", "x": None, "y": "y.txt"} and len(import_args(window, "update_file_status")) == 2 and loads == []

    def test_warnings_are_shown_in_the_validation_label(self, window, monkeypatch):
        self.paths(window)
        spy(monkeypatch, window, "on_manual_file_changed")

        window.on_auto_detection_completed(self.result(warnings=["first", "second"]))

        assert window.import_panel.validation_label.text() == "first<br>second"

    def test_a_complete_set_is_loaded(self, window, monkeypatch):
        self.paths(window)
        loads = spy(monkeypatch, window, "on_manual_file_changed")

        window.on_auto_detection_completed(self.result())

        assert len(loads) == 1


class TestManualFiles:
    @pytest.fixture
    def loading(self, window, monkeypatch):
        window.import_panel.file_paths = {"header": "h.txt", "x": "x.txt", "y": "y.txt"}
        window.loader_calls = []
        meta = metadata()
        monkeypatch.setattr(module, "parse_header", lambda path: (window.loader_calls.append(("header", path)), meta)[1])
        monkeypatch.setattr(module, "load_x_axis", lambda path: (window.loader_calls.append(("x", path)), AXIS)[1])
        monkeypatch.setattr(module, "load_y_data", lambda path: (window.loader_calls.append(("y", path)), np.zeros(66))[1])
        monkeypatch.setattr(module, "validate_dataset", lambda m, x, y: ("report", m, x, y))
        window.validated = spy(monkeypatch, window, "on_validation_completed")
        window.meta = meta

        return window

    def test_without_all_files_only_the_button_state_updates(self, window, monkeypatch):
        window.import_panel.file_paths = {"header": "h.txt", "x": None, "y": "y.txt"}
        validated = spy(monkeypatch, window, "on_validation_completed")

        window.on_manual_file_changed()

        assert import_names(window) == ["update_generate_button_state"] and validated == []

    def test_all_files_are_loaded_and_validated(self, loading):
        loading.on_manual_file_changed()

        assert loading.loader_calls == [("header", "h.txt"), ("x", "x.txt"), ("y", "y.txt")]
        args = loading.validated[0][0]
        assert args[0][0] == "report" and args[1] is loading.meta and args[2] is AXIS and args[3].shape == (66,)

    def test_a_loading_error_clears_the_preview_and_is_reported(self, loading, monkeypatch):
        cleared = spy(monkeypatch, loading.preview_panel, "clear_preview")
        monkeypatch.setattr(module, "parse_header", lambda path: (_ for _ in ()).throw(ValueError("bad header")))

        loading.on_manual_file_changed()

        assert len(cleared) == 1 and loading.errors == [("Dataset validation failed", "bad header")] and import_names(loading) == ["update_generate_button_state"]


class TestValidationCompleted:
    @pytest.fixture
    def valid(self, window, monkeypatch):
        window.import_panel.file_paths = {"header": "h.txt", "x": "x.txt", "y": "y.txt"}
        window.loaded = []
        window.reshape_calls = []
        monkeypatch.setattr(module, "load_x_axis", lambda path: (window.loaded.append(("x", path)), AXIS)[1])
        monkeypatch.setattr(module, "load_y_data", lambda path: (window.loaded.append(("y", path)), np.zeros(66))[1])

        def reshape(y_values, meta, ordering):
            window.reshape_calls.append((y_values, meta, ordering))

            return make_spectra()

        monkeypatch.setattr(module, "reshape_y_data", reshape)
        monkeypatch.setattr(module, "create_relative_coordinates", lambda meta: (np.zeros((2, 3)), np.ones((2, 3))))
        window.report = SimpleNamespace(is_valid=True)

        return window

    def test_an_invalid_report_clears_everything(self, window, monkeypatch):
        cleared = spy(monkeypatch, window.preview_panel, "clear_preview")
        resets = spy(monkeypatch, window, "_reset_workflow_controls")
        report = SimpleNamespace(is_valid=False)

        window.on_validation_completed(report, metadata(), AXIS, np.zeros(66))

        assert window.current_validation_report is report and import_args(window, "update_validation_summary") == [(report,)]
        assert len(cleared) == 1 and len(resets) == 1 and window.current_dataset is None

    def test_a_valid_report_without_metadata_clears_everything(self, window, monkeypatch):
        cleared = spy(monkeypatch, window.preview_panel, "clear_preview")
        resets = spy(monkeypatch, window, "_reset_workflow_controls")

        window.on_validation_completed(SimpleNamespace(is_valid=True))

        assert len(cleared) == 1 and len(resets) == 1 and window.current_dataset is None

    def test_a_valid_dataset_is_stored(self, valid):
        meta = metadata()
        valid.on_validation_completed(valid.report, meta, AXIS, np.zeros(66))

        dataset = valid.current_dataset
        assert isinstance(dataset, SpectralDataset) and dataset.metadata is meta and dataset.spectral_axis is AXIS
        assert dataset.spectra.shape == (2, 3, 11) and dataset.x_coordinates.sum() == 0 and dataset.y_coordinates.sum() == 6
        assert dataset.source_files == {"header": "h.txt", "x": "x.txt", "y": "y.txt"} and valid.loaded == []
        assert valid.reshape_calls[0][1:] == (meta, "spectrum_per_pixel")

    def test_missing_arrays_are_loaded_from_the_files(self, valid):
        valid.on_validation_completed(valid.report, metadata())

        assert valid.loaded == [("x", "x.txt"), ("y", "y.txt")] and valid.current_dataset.spectral_axis is AXIS

    def test_the_preview_and_controls_are_set_up(self, valid):
        meta = metadata()
        valid.on_validation_completed(valid.report, meta, AXIS, np.zeros(66))

        assert valid.preview_panel.current_spectra.shape == (2, 3, 11) and valid.preview_panel.current_metadata is meta
        assert import_args(valid, "set_header_information") == [(meta,)] and import_args(valid, "enable_roi_controls") == [(100.0, 200.0)]
        assert import_args(valid, "enable_peak_detection") == [(False,)] and import_args(valid, "enable_calibration_controls") == [(True,)]
        assert valid.summaries == [True] and status(valid) == "Validated dataset loaded into preview."

    def test_earlier_roi_and_calibration_state_is_reset(self, valid):
        activate_roi(valid)
        valid.calibration_result = "old"
        valid.calibrated_dataset = "old"

        valid.on_validation_completed(valid.report, metadata(), AXIS, np.zeros(66))

        assert valid.spectral_roi.active is False and valid.calibration_result is None and valid.calibrated_dataset is None

    def test_a_preview_failure_is_reported(self, valid, monkeypatch):
        cleared = spy(monkeypatch, valid.preview_panel, "clear_preview")
        monkeypatch.setattr(module, "reshape_y_data", lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("bad shape")))

        valid.on_validation_completed(valid.report, metadata(), AXIS, np.zeros(66))

        assert valid.errors == [("Preview creation failed", "bad shape")] and len(cleared) == 1 and status(valid) == "Preview creation failed."

    def test_resetting_the_workflow_controls(self, window):
        activate_roi(window)
        window.calibration_result = "old"
        window.calibrated_dataset = "old"

        window._reset_workflow_controls()

        assert window.spectral_roi.active is False and window.calibration_result is None and window.calibrated_dataset is None
        assert window.import_calls == [
            ("disable_roi_controls", (), {}), ("enable_peak_detection", (False,), {}), ("set_detected_peaks", ([],), {}),
            ("set_reference_peak_candidates", ([],), {}), ("enable_calibration_controls", (False,), {}),
        ]


class TestRepresentativeSpectrum:
    @pytest.mark.parametrize("mode, text", [
        ("mean", "Mean spectrum"), ("median", "Median spectrum"), ("selected_pixel", "Selected pixel"), ("other", "other"),
    ])
    def test_the_status_names_the_source(self, window, mode, text):
        window.on_representative_mode_changed(mode)

        assert status(window) == f"Representative source: {text}"

    def test_the_status_names_the_pixel(self, window):
        window.on_representative_pixel_selected(2, 3)

        assert status(window) == "Representative pixel selected: row 2, column 3"

    def test_without_data_there_is_no_spectrum(self, window):
        with pytest.raises(ValueError, match="Load a valid dataset first."):
            window._get_representative_spectrum()

    def test_without_a_pixel_there_is_no_spectrum(self, window):
        load_preview(window)
        window.preview_panel.representative_mode = "selected_pixel"
        window.preview_panel.selected_pixel = None

        with pytest.raises(ValueError, match="Select a representative pixel."):
            window._get_representative_spectrum()

    def test_the_active_spectrum_is_returned_as_arrays(self, window):
        load_preview(window)

        x_values, y_values = window._get_representative_spectrum()

        assert x_values.tolist() == AXIS.tolist() and np.allclose(y_values, np.median(make_spectra(), axis=(0, 1)))

    def test_the_roi_spectrum_needs_an_roi(self, window):
        load_preview(window)

        with pytest.raises(ValueError, match="Select and show an ROI first."):
            window._get_current_roi_spectrum()

    def test_the_roi_spectrum_needs_three_points(self, window):
        load_preview(window)
        activate_roi(window, 100.0, 110.0)

        with pytest.raises(ValueError, match="at least three spectral points"):
            window._get_current_roi_spectrum()

    def test_the_roi_spectrum_is_cut_to_the_roi(self, window):
        load_preview(window)
        activate_roi(window, 160.0, 120.0)

        x_values, y_values = window._get_current_roi_spectrum()

        assert x_values.tolist() == [120.0, 130.0, 140.0, 150.0, 160.0] and np.allclose(y_values, np.median(make_spectra(), axis=(0, 1))[2:7])


class TestPeakFiltering:
    def test_without_peaks_nothing_is_filtered(self, window):
        assert window._filter_peaks_to_roi(100.0, 200.0) == ([], 0) and window.import_calls == []

    def test_peaks_outside_the_roi_are_dropped_and_the_rest_renumbered(self, window):
        window.preview_panel.detected_peaks = [peak(1, 190.0), peak(2, 110.0), peak(3, 150.0)]

        retained, removed = window._filter_peaks_to_roi(120.0, 200.0)

        assert [(item.x_position, item.peak_id) for item in retained] == [(150.0, 1), (190.0, 2)] and removed == 1
        assert window.preview_panel.detected_peaks == retained
        assert import_args(window, "set_detected_peaks") == [(retained,)] and import_args(window, "set_reference_peak_candidates") == [(retained,)]

    def test_the_roi_bounds_are_inclusive(self, window):
        window.preview_panel.detected_peaks = [peak(1, 120.0), peak(2, 200.0)]

        retained, removed = window._filter_peaks_to_roi(120.0, 200.0)

        assert len(retained) == 2 and removed == 0


class TestRoiCallbacks:
    def test_showing_an_roi_stores_and_applies_it(self, window, monkeypatch):
        shown = spy(monkeypatch, window.preview_panel, "set_roi")

        window.on_roi_show_requested(120.0, 200.0)

        assert (window.spectral_roi.start, window.spectral_roi.end, window.spectral_roi.active) == (120.0, 200.0, True)
        assert shown == [((120.0, 200.0), {"emit_signal": False})]
        assert import_args(window, "set_roi_limits") == [(120.0, 200.0)] and import_args(window, "set_roi_active") == [(True,)]
        assert import_args(window, "enable_peak_detection") == [(True,)] and import_args(window, "set_workflow_status") == [("ROI active. Detect peaks or generate a heat map.",)]
        assert window.summaries == [True]

    def test_the_status_counts_retained_peaks(self, window, monkeypatch):
        spy(monkeypatch, window.preview_panel, "set_roi")

        window.on_roi_show_requested(120.0, 200.0)

        assert status(window) == "ROI displayed: 120 to 200. 0 peak(s) retained. Calibration is retained."

    def test_the_status_counts_removed_peaks(self, window, monkeypatch):
        spy(monkeypatch, window.preview_panel, "set_roi")
        window.preview_panel.detected_peaks = [peak(1, 110.0), peak(2, 150.0), peak(3, 190.0)]

        window.on_roi_show_requested(120.0, 200.0)

        assert status(window) == "ROI displayed: 120 to 200. 2 peak(s) retained; 1 outside ROI removed. Calibration is retained."

    def test_undoing_the_roi_clears_dependent_state(self, window, monkeypatch):
        activate_roi(window)
        cleared = spy(monkeypatch, window.preview_panel, "clear_roi")
        window.preview_panel.detected_peaks = [peak(1, 150.0)]

        window.on_roi_undo_requested()

        assert window.spectral_roi.active is False and len(cleared) == 1 and window.preview_panel.detected_peaks == []
        assert import_names(window) == ["set_detected_peaks", "set_reference_peak_candidates", "enable_peak_detection", "reset_roi_defaults"]
        assert import_args(window, "enable_peak_detection") == [(False,)] and window.summaries == [True]
        assert status(window) == "ROI cleared. Calibration is retained."

    def test_a_dragged_roi_is_synchronised(self, window):
        window.current_dataset = SimpleNamespace(spectral_axis=AXIS)

        window.on_preview_roi_changed(120.0, 180.0)

        assert (window.spectral_roi.start, window.spectral_roi.end, window.spectral_roi.active) == (120.0, 180.0, True)
        assert import_args(window, "set_roi_limits") == [(120.0, 180.0)] and import_args(window, "set_roi_active") == [(True,)]
        assert import_args(window, "enable_peak_detection") == [(True,)] and window.summaries == [True]
        assert status(window) == "ROI changed; detected peaks retained. Calibration is retained."

    @pytest.mark.parametrize("start, end", [(100.0, 110.0), (150.0, 150.0), (150.0, 155.0)])
    def test_a_small_roi_disables_peak_detection(self, window, start, end):
        window.current_dataset = SimpleNamespace(spectral_axis=AXIS)

        window.on_preview_roi_changed(start, end)

        assert import_args(window, "enable_peak_detection") == [(False,)]

    def test_without_a_dataset_peak_detection_is_untouched(self, window):
        window.on_preview_roi_changed(120.0, 180.0)

        assert import_args(window, "enable_peak_detection") == []

    def test_a_dragged_roi_drops_outside_peaks(self, window):
        window.current_dataset = SimpleNamespace(spectral_axis=AXIS)
        window.preview_panel.detected_peaks = [peak(1, 110.0), peak(2, 150.0)]

        window.on_preview_roi_changed(120.0, 180.0)

        assert status(window) == "ROI changed; 1 peak(s) outside the ROI removed. Calibration is retained." and len(window.preview_panel.detected_peaks) == 1

    def test_a_cleared_preview_roi_is_synchronised(self, window):
        activate_roi(window)
        window.preview_panel.detected_peaks = [peak(1, 150.0)]

        window.on_preview_roi_cleared()

        assert window.spectral_roi.active is False and window.preview_panel.detected_peaks == [] and window.summaries == [True]
        assert import_names(window) == ["set_detected_peaks", "set_reference_peak_candidates", "enable_peak_detection", "reset_roi_defaults"]


SETTINGS = {"prominence_fraction": 0.1, "minimum_distance_points": 2, "minimum_width_points": 1.5}


class TestPeakDetection:
    @pytest.fixture
    def detecting(self, window, monkeypatch):
        load_preview(window)
        activate_roi(window)
        window.detect_calls = []
        window.found = [peak(1, 130.0), peak(2, 170.0)]

        def detect(x_values, y_values, **kwargs):
            window.detect_calls.append((x_values, y_values, kwargs))

            return window.found

        monkeypatch.setattr(module, "detect_roi_peaks", detect)

        return window

    def test_the_roi_spectrum_is_searched_with_the_chosen_settings(self, detecting):
        x_roi, y_roi = detecting._get_current_roi_spectrum()

        detecting.on_peak_detection_requested(SETTINGS)

        x_values, y_values, kwargs = detecting.detect_calls[0]
        assert x_values.tolist() == x_roi.tolist() and y_values.tolist() == y_roi.tolist()
        assert kwargs == {
            "minimum_prominence": pytest.approx(0.1 * (y_roi.max() - y_roi.min())), "minimum_distance_points": 2, "minimum_width_points": 1.5,
        }

    def test_the_found_peaks_are_shown_and_offered_as_references(self, detecting):
        detecting.on_peak_detection_requested(SETTINGS)

        assert detecting.preview_panel.detected_peaks == detecting.found and [item.raw_x_position for item in detecting.found] == [130.0, 170.0]
        assert import_args(detecting, "set_detected_peaks") == [(detecting.found,)] and import_args(detecting, "set_reference_peak_candidates") == [(detecting.found,)]
        assert import_args(detecting, "enable_calibration_controls") == [(True,)] and detecting.summaries == [True]
        assert import_args(detecting, "set_workflow_status") == [("Peaks detected. Select a target or generate using the strongest ROI peak.",)]
        assert status(detecting) == "Detected 2 ROI peak(s)."

    def test_detection_needs_an_roi(self, window):
        load_preview(window)

        window.on_peak_detection_requested(SETTINGS)

        assert window.errors == [("Peak detection failed", "Select and show an ROI first.")]

    def test_a_detection_error_is_reported(self, detecting, monkeypatch):
        monkeypatch.setattr(module, "detect_roi_peaks", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("no peaks")))

        detecting.on_peak_detection_requested(SETTINGS)

        assert detecting.errors == [("Peak detection failed", "no peaks")]

    def test_a_missing_setting_is_reported(self, detecting):
        detecting.on_peak_detection_requested({})

        assert detecting.errors[0][0] == "Peak detection failed"


class TestPeakEditing:
    def test_clearing_the_peaks(self, window, monkeypatch):
        cleared = spy(monkeypatch, window.preview_panel, "clear_detected_peaks")

        window.on_peak_clear_requested()

        assert len(cleared) == 1 and import_args(window, "set_detected_peaks") == [([],)] and import_args(window, "set_reference_peak_candidates") == [([],)]
        assert window.summaries == [True] and status(window) == "Detected peaks and target selection cleared."

    def test_removing_a_peak_renumbers_the_rest(self, window):
        window.preview_panel.detected_peaks = [peak(1, 110.0), peak(2, 150.0), peak(3, 190.0)]

        window.on_peak_remove_requested(2)

        remaining = window.preview_panel.detected_peaks
        assert [(item.x_position, item.peak_id) for item in remaining] == [(110.0, 1), (190.0, 2)]
        assert import_args(window, "set_detected_peaks") == [(remaining,)] and import_args(window, "enable_calibration_controls") == [(True,)]
        assert window.summaries == [True] and status(window) == "Removed Peak 2."

    def test_approval_is_updated_and_the_spectrum_redrawn(self, window, qtbot, monkeypatch):
        redraws = spy(monkeypatch, window.preview_panel, "update_representative_spectrum")
        window.preview_panel.detected_peaks = [peak(1, 110.0), peak(2, 150.0)]

        window.on_peak_approval_changed(2, False)

        assert [item.approved for item in window.preview_panel.detected_peaks] == [True, False] and len(redraws) == 1
        assert import_args(window, "enable_calibration_controls") == [(True,)] and window.summaries == [True] and status(window) == "Peak 2 excluded."

        qtbot.waitUntil(lambda: import_args(window, "set_reference_peak_candidates") != [])

        assert import_args(window, "set_reference_peak_candidates")[0][0] == window.preview_panel.detected_peaks

    def test_approving_again_reports_it(self, window, monkeypatch):
        spy(monkeypatch, window.preview_panel, "update_representative_spectrum")
        window.preview_panel.detected_peaks = [peak(1, 110.0, approved=False)]

        window.on_peak_approval_changed(1, True)

        assert window.preview_panel.detected_peaks[0].approved is True and status(window) == "Peak 1 approved."

    def test_an_unknown_peak_changes_nothing(self, window, monkeypatch):
        spy(monkeypatch, window.preview_panel, "update_representative_spectrum")
        window.preview_panel.detected_peaks = [peak(1, 110.0)]

        window.on_peak_approval_changed(9, False)

        assert window.preview_panel.detected_peaks[0].approved is True

    def test_manual_adding_starts_click_to_add_mode(self, window, monkeypatch):
        started = spy(monkeypatch, window.preview_panel, "start_manual_peak_selection")

        window.on_peak_manual_add_requested()

        assert len(started) == 1 and status(window) == "Click the representative spectrum to add a peak."
