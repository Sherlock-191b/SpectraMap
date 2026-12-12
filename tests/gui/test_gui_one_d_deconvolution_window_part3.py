# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D deconvolution window, third part: manual seeding, seed reading, seed markers and the start of a run."""

from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.colors import to_hex
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QTableWidgetItem

from spectramap.gui import one_d_deconvolution_window as module
from spectramap.gui.one_d_deconvolution_window import OneDDeconvolutionWindow

pytestmark = pytest.mark.gui

X_LABEL = "Raman shift (cm-1)"
Y_LABEL = "Intensity (a.u.)"
MANUAL = "Manual Peak Count"
AUTO = "Auto Select 1\u20135 Peaks"


def build(qtbot):
    window = OneDDeconvolutionWindow(np.linspace(100.0, 200.0, 11), np.linspace(0.0, 10.0, 11), X_LABEL, Y_LABEL, "ROI: 100 to 200")
    qtbot.addWidget(window)

    return window


@pytest.fixture
def window(qtbot):
    return build(qtbot)


def spy(monkeypatch, target, name):
    calls = []
    monkeypatch.setattr(target, name, lambda *a, **k: calls.append((a, k)))

    return calls


def set_rows(window, rows):
    window.peak_count_spin.setValue(len(rows))
    window.seed_table.setRowCount(len(rows))

    for index, values in enumerate(rows):
        window._set_seed_row(index, *values)


def texts(window, column):
    return [window.seed_table.item(row, column).text() for row in range(window.seed_table.rowCount())]


class TestSeedingSetup:
    def test_the_seed_table_starts_hidden(self, window):
        assert window.seed_widget.isHidden()

    def test_the_mixing_column_is_only_shown_for_pseudo_voigt(self, window):
        assert window.seed_table.isColumnHidden(3)

        window.model_combo.setCurrentText("Pseudo-Voigt")

        assert not window.seed_table.isColumnHidden(3)

        window.model_combo.setCurrentText("Gaussian")

        assert window.seed_table.isColumnHidden(3)

    def test_the_seeding_choice_refreshes_the_visibility(self, window, monkeypatch):
        refreshes = spy(monkeypatch, window, "_refresh_seeding_visibility")

        window.seeding_combo.setCurrentText("Manual")

        assert len(refreshes) == 1

    def test_the_fill_button_fills_the_table(self, window):
        window.fill_seeds_button.click()

        assert window.seed_table.rowCount() == 2

    def test_the_pick_button_switches_the_toolbar_mode(self, window, monkeypatch):
        modes = spy(monkeypatch, window.plot_toolbar, "set_mode")
        window.seed_table.setRowCount(1)

        window.pick_centers_button.click()

        assert modes == [(("pick",), {})] and window.seed_table.currentRow() == 0
        assert window.status_label.text() == "Click the preview to set peak centers, one row at a time. Click the button again to finish."

        window.pick_centers_button.click()

        assert modes[-1] == (("normal",), {})

    def test_a_picked_point_reaches_the_seed_table(self, window):
        set_rows(window, [(None, None, None, None), (None, None, None, None)])

        window.plot_toolbar.point_picked.emit(150.0, 1.0)

        assert texts(window, 0) == ["150", ""]

    def test_a_toolbar_mode_change_updates_the_pick_button(self, window):
        window.plot_toolbar.mode_changed.emit("pick")

        assert window.pick_centers_button.isChecked()


class TestSeedingVisibility:
    @pytest.fixture
    def refreshing(self, window, monkeypatch):
        window.pick_available = spy(monkeypatch, window.plot_toolbar, "set_pick_available")
        window.filled = spy(monkeypatch, window, "_fill_seeds_automatically")
        window.redrawn = spy(monkeypatch, window, "_redraw_for_seeds")
        window.stopped = spy(monkeypatch, window, "_stop_picking_centers")

        return window

    def test_automatic_mode_hides_the_seed_table(self, refreshing):
        refreshing.mode_combo.setCurrentText(AUTO)
        refreshing.pick_available.clear()
        refreshing.redrawn.clear()

        refreshing._refresh_seeding_visibility()

        assert not refreshing.seeding_combo.isEnabled() and refreshing.seed_widget.isHidden()
        assert refreshing.pick_available == [((False,), {})] and len(refreshing.stopped) == 1 and len(refreshing.redrawn) == 1

    def test_manual_mode_with_automatic_seeds_hides_the_table(self, refreshing):
        refreshing.mode_combo.setCurrentText(MANUAL)

        refreshing._refresh_seeding_visibility()

        assert refreshing.seeding_combo.isEnabled() and refreshing.seed_widget.isHidden() and refreshing.pick_available[-1] == ((False,), {})

    def test_manual_seeds_show_the_table_and_fill_it_when_the_count_is_wrong(self, refreshing):
        refreshing.mode_combo.setCurrentText(MANUAL)
        refreshing.seeding_combo.setCurrentText("Manual")
        refreshing.filled.clear()

        refreshing._refresh_seeding_visibility()

        assert not refreshing.seed_widget.isHidden() and refreshing.pick_available[-1] == ((True,), {}) and len(refreshing.filled) == 1

    def test_manual_seeds_with_a_matching_table_only_redraw(self, refreshing):
        refreshing.mode_combo.setCurrentText(MANUAL)
        refreshing.seeding_combo.setCurrentText("Manual")
        refreshing.seed_table.setRowCount(2)
        refreshing.filled.clear()
        refreshing.redrawn.clear()

        refreshing._refresh_seeding_visibility()

        assert refreshing.filled == [] and len(refreshing.redrawn) == 1

    def test_the_seeding_choice_is_only_enabled_in_manual_mode(self, window):
        window.mode_combo.setCurrentText(MANUAL)

        assert window.seeding_combo.isEnabled()

        window.mode_combo.setCurrentText(AUTO)

        assert not window.seeding_combo.isEnabled()

    def test_input_changes_refill_a_visible_table(self, window, monkeypatch):
        window.mode_combo.setCurrentText(MANUAL)
        window.seeding_combo.setCurrentText("Manual")
        filled = spy(monkeypatch, window, "_fill_seeds_automatically")

        window._seed_inputs_changed()

        assert len(filled) == 1

    def test_input_changes_leave_a_hidden_table_alone(self, window, monkeypatch):
        filled = spy(monkeypatch, window, "_fill_seeds_automatically")

        window._seed_inputs_changed(1, 2, 3)

        assert filled == []

    def test_a_redraw_needs_a_visible_window(self, window, monkeypatch):
        draws = spy(monkeypatch, window, "_draw_plot")

        window._redraw_for_seeds()

        assert draws == []

        window.show()
        draws.clear()
        window._redraw_for_seeds()

        assert len(draws) == 1


class TestSeedRows:
    def test_a_row_is_filled_with_checkable_editable_cells(self, window):
        window.seed_table.setRowCount(1)

        window._set_seed_row(0, 150.0, 5.5, None, 0.25)

        assert texts(window, 0) == ["150"] and [window.seed_table.item(0, column).text() for column in range(4)] == ["150", "5.5", "", "0.25"]

        for column in range(4):
            item = window.seed_table.item(0, column)

            assert item.checkState() == Qt.CheckState.Unchecked and item.flags() & Qt.ItemFlag.ItemIsUserCheckable and item.flags() & Qt.ItemFlag.ItemIsEditable

    def test_the_automatic_seeds_fill_the_table(self, window, monkeypatch):
        calls = []
        redraws = spy(monkeypatch, window, "_redraw_for_seeds")

        def seeds(x_values, y_values, count, direction):
            calls.append((x_values, y_values, count, direction))

            return [{"center": 130.0, "height": 4.0, "fwhm": 10.0}, {"center": 170.0, "height": 3.0, "fwhm": 8.0, "mixing": 0.5}]

        monkeypatch.setattr(module, "automatic_seed_parameters", seeds)

        window._fill_seeds_automatically()

        assert calls[0][0] is window.x_values and calls[0][1] is window.y_values and calls[0][2:] == (2, window.direction_combo.currentText())
        assert texts(window, 0) == ["130", "170"] and texts(window, 1) == ["4", "3"] and texts(window, 2) == ["10", "8"] and texts(window, 3) == ["", "0.5"]
        assert window._seed_table_syncing is False and len(redraws) == 1

    def test_missing_seeds_leave_blank_rows(self, window, monkeypatch):
        monkeypatch.setattr(module, "automatic_seed_parameters", lambda *args: [{"center": 130.0}])

        window._fill_seeds_automatically()

        assert texts(window, 0) == ["130", ""] and texts(window, 1) == ["", ""]

    def test_a_failing_seed_search_leaves_blank_rows(self, window, monkeypatch):
        monkeypatch.setattr(module, "automatic_seed_parameters", lambda *args: (_ for _ in ()).throw(RuntimeError("no peaks")))

        window._fill_seeds_automatically()

        assert window.seed_table.rowCount() == 2 and texts(window, 0) == ["", ""]

    def test_the_row_count_follows_the_peak_count(self, window, monkeypatch):
        monkeypatch.setattr(module, "automatic_seed_parameters", lambda *args: [])
        window.peak_count_spin.setValue(4)

        window._fill_seeds_automatically()

        assert window.seed_table.rowCount() == 4

    def test_an_edited_cell_redraws_unless_syncing(self, window, monkeypatch):
        window.seed_table.setRowCount(1)
        window._set_seed_row(0, 150.0, None, None, None)
        redraws = spy(monkeypatch, window, "_redraw_for_seeds")

        window.seed_table.item(0, 0).setText("160")

        assert len(redraws) == 1

        redraws.clear()
        window._seed_table_syncing = True
        window._seed_item_changed(None)

        assert redraws == []

        window._seed_table_syncing = False
        window._seed_item_changed(None)

        assert len(redraws) == 1


class TestPicking:
    def test_picking_starts_on_the_first_row(self, window, monkeypatch):
        modes = spy(monkeypatch, window.plot_toolbar, "set_mode")
        window.seed_table.setRowCount(2)

        window._toggle_pick_centers(True)

        assert window.seed_table.currentRow() == 0 and modes == [(("pick",), {})]

    def test_picking_keeps_the_current_row(self, window, monkeypatch):
        spy(monkeypatch, window.plot_toolbar, "set_mode")
        window.seed_table.setRowCount(3)
        window.seed_table.setCurrentCell(2, 0)

        window._toggle_pick_centers(True)

        assert window.seed_table.currentRow() == 2

    def test_finishing_returns_to_normal_mode(self, window, monkeypatch):
        modes = spy(monkeypatch, window.plot_toolbar, "set_mode")

        window._toggle_pick_centers(False)

        assert modes == [(("normal",), {})]

    def test_stopping_only_acts_while_picking(self, window, monkeypatch):
        modes = spy(monkeypatch, window.plot_toolbar, "set_mode")
        monkeypatch.setattr(window.plot_toolbar, "mode", "normal", raising=False)

        window._stop_picking_centers()

        assert modes == []

        monkeypatch.setattr(window.plot_toolbar, "mode", "pick", raising=False)
        window._stop_picking_centers()

        assert modes == [(("normal",), {})]

    def test_a_toolbar_mode_change_syncs_the_button_without_toggling(self, window, monkeypatch):
        toggled = []
        window.pick_centers_button.toggled.connect(toggled.append)
        redraws = spy(monkeypatch, window, "_redraw_for_seeds")

        window._on_toolbar_mode_changed("pick")

        assert window.pick_centers_button.isChecked() and toggled == [] and len(redraws) == 1

        window._on_toolbar_mode_changed("normal")

        assert not window.pick_centers_button.isChecked() and toggled == []

    def test_a_picked_point_sets_the_center_and_clears_unfixed_estimates(self, window, monkeypatch):
        set_rows(window, [(None, 5.0, 10.0, None), (None, 4.0, 8.0, None)])
        window.seed_table.item(0, 2).setCheckState(Qt.CheckState.Checked)
        window.seed_table.setCurrentCell(0, 0)
        redraws = spy(monkeypatch, window, "_redraw_for_seeds")

        window._on_seed_pick(150.123456789, 3.0)

        assert texts(window, 0) == ["150.123", ""] and texts(window, 1) == ["", "4"] and texts(window, 2) == ["10", "8"]
        assert window.seed_table.currentRow() == 1 and len(redraws) == 1 and window._seed_table_syncing is False

    def test_the_last_row_stays_selected_after_the_last_pick(self, window):
        set_rows(window, [(None, None, None, None), (None, None, None, None)])
        window.seed_table.setCurrentCell(1, 0)

        window._on_seed_pick(170.0, 0.0)

        assert texts(window, 0) == ["", "170"] and window.seed_table.currentRow() == 1

    def test_without_a_current_row_the_first_row_is_used(self, window):
        set_rows(window, [(None, None, None, None), (None, None, None, None)])
        window.seed_table.setCurrentCell(-1, -1)

        window._on_seed_pick(120.0, 0.0)

        assert texts(window, 0)[0] == "120"

    def test_a_pick_without_rows_is_ignored(self, window, monkeypatch):
        redraws = spy(monkeypatch, window, "_redraw_for_seeds")

        window._on_seed_pick(150.0, 0.0)

        assert redraws == []


class TestReadingSeeds:
    def test_the_table_must_match_the_peak_count(self, window):
        window.peak_count_spin.setValue(3)
        window.seed_table.setRowCount(2)

        with pytest.raises(ValueError, match="The seed table does not match the peak count. Click Fill Automatically."):
            window._read_seed_parameters()

    def test_values_are_read_and_blank_estimates_skipped(self, window):
        set_rows(window, [(150.0, 5.0, 12.0, None), (170.0, None, 8.0, None)])

        assert window._read_seed_parameters() == [{"center": 150.0, "height": 5.0, "fwhm": 12.0}, {"center": 170.0, "fwhm": 8.0}]

    def test_ticked_cells_are_marked_fixed(self, window):
        set_rows(window, [(150.0, 5.0, 12.0, None), (170.0, 4.0, 8.0, None)])
        window.seed_table.item(0, 1).setCheckState(Qt.CheckState.Checked)
        window.seed_table.item(1, 0).setCheckState(Qt.CheckState.Checked)

        entries = window._read_seed_parameters()

        assert entries[0] == {"center": 150.0, "height": 5.0, "fwhm": 12.0, "fixed_height": True}
        assert entries[1] == {"center": 170.0, "height": 4.0, "fwhm": 8.0, "fixed_center": True}

    def test_mixing_is_only_read_for_pseudo_voigt(self, window):
        set_rows(window, [(150.0, 5.0, 12.0, 0.4), (170.0, 4.0, 8.0, None)])

        assert "mixing" not in window._read_seed_parameters()[0]

        window.model_combo.setCurrentText("Pseudo-Voigt")
        entries = window._read_seed_parameters()

        assert entries[0]["mixing"] == 0.4 and "mixing" not in entries[1]

    @pytest.mark.parametrize("rows, message", [
        ([(None, 5.0, 12.0, None), (170.0, None, None, None)], "Peak 1 needs a center."),
        ([(150.0, None, None, None), (None, None, None, None)], "Peak 2 needs a center."),
        ([("abc", 5.0, 12.0, None), (170.0, None, None, None)], "Peak 1: 'abc' is not a number for center."),
        ([(150.0, "x", 12.0, None), (170.0, None, None, None)], "Peak 1: 'x' is not a number for height."),
        ([(float("inf"), 5.0, 12.0, None), (170.0, None, None, None)], "Peak 1: the center must be a finite number."),
        ([(500.0, 5.0, 12.0, None), (170.0, None, None, None)], "Peak 1: the center 500 is outside the ROI (100 to 200)."),
        ([(150.0, 5.0, 0.0, None), (170.0, None, None, None)], "Peak 1: the FWHM must be positive."),
        ([(150.0, 5.0, -2.0, None), (170.0, None, None, None)], "Peak 1: the FWHM must be positive."),
    ])
    def test_invalid_cells_are_explained(self, window, rows, message):
        window.peak_count_spin.setValue(len(rows))
        window.seed_table.setRowCount(len(rows))

        for index, values in enumerate(rows):
            for column, value in enumerate(values):
                if isinstance(value, str):
                    item = QTableWidgetItem(value)
                else:
                    item = QTableWidgetItem("" if value is None else repr(value))

                window.seed_table.setItem(index, column, item)

        with pytest.raises(ValueError) as error:
            window._read_seed_parameters()

        assert str(error.value) == message

    def test_a_fixed_cell_needs_a_value(self, window):
        set_rows(window, [(150.0, None, None, None), (170.0, None, None, None)])
        window.seed_table.item(0, 1).setCheckState(Qt.CheckState.Checked)

        with pytest.raises(ValueError, match="Peak 1: the fixed height needs a value."):
            window._read_seed_parameters()

    def test_the_mixing_must_be_between_zero_and_one(self, window):
        window.model_combo.setCurrentText("Pseudo-Voigt")
        set_rows(window, [(150.0, 5.0, 12.0, 1.5), (170.0, None, None, None)])

        with pytest.raises(ValueError, match="Peak 1: the mixing must be between 0 and 1."):
            window._read_seed_parameters()

    def test_the_ends_of_the_roi_are_accepted(self, window):
        set_rows(window, [(100.0, None, None, None), (200.0, None, None, None)])

        assert [entry["center"] for entry in window._read_seed_parameters()] == [100.0, 200.0]


class TestSeedMarkers:
    def prepare(self, window, rows=((130.0,), (170.0,))):
        window.mode_combo.setCurrentText(MANUAL)
        window.seeding_combo.setCurrentText("Manual")
        set_rows(window, [(row[0], None, None, None) for row in rows])
        window.axes.clear()

    def test_the_centers_are_marked_while_seeding(self, window):
        self.prepare(window)

        window._draw_seed_markers()

        lines = window.axes.get_lines()
        assert len(lines) == 2 and all(to_hex(line.get_color()) == "#2ca02c" and line.get_linestyle() == "-." for line in lines)
        assert [line.get_xdata().tolist() for line in lines] == [[130.0, 130.0], [170.0, 170.0]] and [text.get_text() for text in window.axes.texts] == ["1", "2"]

    def test_blank_or_invalid_centers_are_skipped(self, window):
        self.prepare(window)
        window.seed_table.item(0, 0).setText("")
        window.seed_table.item(1, 0).setText("abc")

        window._draw_seed_markers()

        assert window.axes.get_lines() == []

    def test_a_missing_cell_is_skipped(self, window):
        self.prepare(window)
        window.seed_table.setItem(0, 0, None)

        window._draw_seed_markers()

        assert len(window.axes.get_lines()) == 1

    def test_nothing_is_drawn_in_automatic_mode(self, window):
        self.prepare(window)
        window.mode_combo.setCurrentText(AUTO)
        window.axes.clear()

        window._draw_seed_markers()

        assert window.axes.get_lines() == []

    def test_nothing_is_drawn_with_automatic_seeds(self, window):
        self.prepare(window)
        window.seeding_combo.setCurrentText("Auto")
        window.axes.clear()

        window._draw_seed_markers()

        assert window.axes.get_lines() == []

    def test_a_fitted_result_hides_the_markers(self, window):
        self.prepare(window)
        window.current_fit_result = object()

        window._draw_seed_markers()

        assert window.axes.get_lines() == []

    def test_a_fitted_result_still_shows_markers_while_picking(self, window):
        self.prepare(window)
        window.current_fit_result = object()
        window.pick_centers_button.setChecked(True)
        window.axes.clear()

        window._draw_seed_markers()

        assert len(window.axes.get_lines()) == 2


class FakeProgress(QObject):
    canceled = Signal()
    instances = []

    def __init__(self, text, cancel_text, minimum, maximum, parent):
        super().__init__()
        self.init_args, self.settings, self.events = (text, cancel_text, minimum, maximum, parent), {}, []
        FakeProgress.instances.append(self)

    def setWindowTitle(self, value):
        self.settings["title"] = value

    def setWindowModality(self, value):
        self.settings["modality"] = value

    def setMinimumDuration(self, value):
        self.settings["duration"] = value

    def setAutoClose(self, value):
        self.settings["auto_close"] = value

    def setAutoReset(self, value):
        self.settings["auto_reset"] = value

    def setLabelText(self, text):
        self.settings["label"] = text

    def show(self):
        self.events.append("show")

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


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

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class FakeWorker(QObject):
    status_changed = Signal(str)
    progress_changed = Signal(int, int)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    instances = []

    def __init__(self, job):
        super().__init__()
        self.job, self.events, self.moved_to = job, [], None
        FakeWorker.instances.append(self)

    def moveToThread(self, thread):
        self.moved_to = thread

    def run(self):
        self.events.append("run")

    def request_cancel(self):
        self.events.append("cancel")


class TestRunStart:
    @pytest.fixture
    def running(self, window, monkeypatch):
        for fake in (FakeProgress, FakeThread, FakeWorker):
            fake.instances = []

        monkeypatch.setattr(module, "QProgressDialog", FakeProgress)
        monkeypatch.setattr(module, "QThread", FakeThread)
        monkeypatch.setattr(module, "CallableWorker", FakeWorker)
        window.handled = {}

        for name in ("_on_fit_progress", "_on_fit_completed", "_on_fit_failed", "_on_fit_cancelled", "_on_cancel_requested"):
            window.handled[name] = []
            monkeypatch.setattr(window, name, lambda *args, _n=name: window.handled[_n].append(args))

        window.warnings = []
        monkeypatch.setattr(module.QMessageBox, "warning", staticmethod(lambda *args: window.warnings.append(args)))
        window.fit_calls = []

        def fit(*args, **kwargs):
            window.fit_calls.append((args, kwargs))

            return window.fit_outcome

        window.fit_outcome = SimpleNamespace(fit_status="success", error_message=None)
        monkeypatch.setattr(module, "fit_multiple_peaks", fit)

        return window

    def test_a_run_in_progress_blocks_a_second_one(self, running):
        running._fit_thread = object()

        running.run_deconvolution()

        assert FakeWorker.instances == [] and running.run_button.isEnabled()

    def test_the_run_is_set_up_with_progress_and_a_worker_thread(self, running):
        running.run_deconvolution()

        progress, thread, worker = FakeProgress.instances[0], FakeThread.instances[0], FakeWorker.instances[0]
        assert not running.run_button.isEnabled() and running.status_label.text() == "Running deconvolution..."
        assert progress.init_args == ("Running deconvolution...", "Cancel", 0, 0, running)
        assert progress.settings == {"title": "Deconvolution", "modality": Qt.WindowModality.WindowModal, "duration": 0, "auto_close": False, "auto_reset": False}
        assert progress.events == ["show"] and running._fit_thread is thread and running._fit_worker is worker and worker.moved_to is thread

    def test_the_worker_signals_reach_the_handlers(self, running):
        running.run_deconvolution()
        progress, thread, worker = FakeProgress.instances[0], FakeThread.instances[0], FakeWorker.instances[0]

        thread.started.emit()
        worker.status_changed.emit("Fitting 2 peaks")
        worker.progress_changed.emit(1, 5)
        worker.completed.emit("outcome")
        worker.failed.emit("boom")
        worker.cancelled.emit()
        progress.canceled.emit()

        assert worker.events == ["run", "cancel"] and progress.settings["label"] == "Fitting 2 peaks"
        assert running.handled["_on_fit_progress"] == [(1, 5)] and running.handled["_on_fit_completed"] == [("outcome",)]
        assert running.handled["_on_fit_failed"] == [("boom",)] and running.handled["_on_fit_cancelled"] == [()] and running.handled["_on_cancel_requested"] == [()]

    def test_automatic_mode_runs_the_automatic_selection(self, running, monkeypatch):
        calls = []
        monkeypatch.setattr(running, "_run_auto_selection", lambda *args: (calls.append(args), "auto outcome")[1])
        running.model_combo.setCurrentText("Gaussian")
        running.baseline_combo.setCurrentText("Linear")

        running.run_deconvolution()
        outcome = FakeWorker.instances[0].job("report", "is_cancelled")

        assert outcome == "auto outcome" and calls == [("Gaussian", "Linear", running.direction_combo.currentText(), "report", "is_cancelled")]
        assert running._pending_fit_settings == {"mode": "Auto Select 1-5 Peaks", "baseline": "Linear", "seeding": "Auto", "seeds": None}

    def test_manual_mode_fits_the_chosen_number_of_peaks(self, running):
        running.mode_combo.setCurrentText(MANUAL)
        running.peak_count_spin.setValue(3)
        running.model_combo.setCurrentText("Pseudo-Voigt")

        running.run_deconvolution()
        outcome = FakeWorker.instances[0].job("report", "is_cancelled")

        args, kwargs = running.fit_calls[0]
        assert args[0] is running.x_values and args[1] is running.y_values
        assert kwargs == {
            "model_name": "Pseudo-Voigt", "baseline_mode": "Constant", "peak_count": 3, "peak_direction": running.direction_combo.currentText(), "seed_parameters": None,
        }
        assert outcome == {"result": running.fit_outcome, "selection_note": "", "auto_results": {}, "auto_decisions": {}, "recommended_peak_count": None}
        assert running._pending_fit_settings == {"mode": "Manual Peak Count", "baseline": "Constant", "seeding": "Auto", "seeds": None}

    @pytest.mark.parametrize("message, expected", [("did not fit", "did not fit"), (None, "Fit did not converge.")])
    def test_a_fit_that_fails_raises_in_the_worker(self, running, message, expected):
        running.mode_combo.setCurrentText(MANUAL)
        running.fit_outcome = SimpleNamespace(fit_status="failed", error_message=message)
        running.run_deconvolution()

        with pytest.raises(RuntimeError, match=expected):
            FakeWorker.instances[0].job("report", "is_cancelled")

    def test_manual_seeds_are_read_and_passed_on(self, running, monkeypatch):
        stopped = spy(monkeypatch, running, "_stop_picking_centers")
        running.mode_combo.setCurrentText(MANUAL)
        running.seeding_combo.setCurrentText("Manual")
        set_rows(running, [(130.0, 4.0, 10.0, None), (170.0, None, None, None)])
        stopped.clear()
        expected = [{"center": 130.0, "height": 4.0, "fwhm": 10.0}, {"center": 170.0}]

        running.run_deconvolution()
        FakeWorker.instances[0].job("report", "is_cancelled")

        assert len(stopped) == 1 and running.fit_calls[0][1]["seed_parameters"] == expected
        assert running._pending_fit_settings == {"mode": "Manual Peak Count", "baseline": "Constant", "seeding": "Manual", "seeds": expected}

    def test_invalid_manual_seeds_stop_the_run_with_a_warning(self, running):
        running.mode_combo.setCurrentText(MANUAL)
        running.seeding_combo.setCurrentText("Manual")
        set_rows(running, [(None, None, None, None), (170.0, None, None, None)])

        running.run_deconvolution()

        assert running.warnings == [(running, "Manual Seeding", "Peak 1 needs a center.")] and FakeWorker.instances == [] and running.run_button.isEnabled()


class TestMissingSeedingControls:
    def test_refreshing_before_the_seeding_controls_exist_does_nothing(self, window):
        del window.seeding_combo

        window._refresh_seeding_visibility()

        assert not hasattr(window, "seeding_combo")

    def test_drawing_markers_before_the_seed_table_exists_does_nothing(self, window):
        del window.seed_table
        window.axes.clear()

        window._draw_seed_markers()

        assert window.axes.get_lines() == []
