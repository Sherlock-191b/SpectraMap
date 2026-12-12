# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 2D deconvolution window: preview canvas, background worker, component table and map launch."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QCheckBox, QComboBox, QPushButton, QTableWidgetItem

from spectramap.analysis import two_d_deconvolution
from spectramap.analysis.two_d_deconvolution import SUPPORTED_MODELS, DeconvolutionComponent
from spectramap.gui import deconvolution_window as module
from spectramap.gui.deconvolution_window import DeconvolutionCanvas, DeconvolutionWindow, DeconvolutionWorker
from spectramap.gui.plot_theme import SEED_COLORS

pytestmark = pytest.mark.gui

AXIS = np.linspace(100.0, 200.0, 101)
SPECTRUM = 10.0 * np.exp(-(((AXIS - 150.0) / 10.0) ** 2)) + 1.0


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))

    return received


def labels(axes):
    return [line.get_label() for line in axes.lines]


class TestCanvas:
    @pytest.fixture
    def canvas(self, qtbot):
        widget = DeconvolutionCanvas()
        qtbot.addWidget(widget)

        return widget

    def test_the_spectrum_is_drawn_with_the_fit_range_shaded(self, canvas):
        canvas.plot_spectrum(AXIS, SPECTRUM, 180.0, 120.0)

        assert labels(canvas.axes) == ["Data"] and len(canvas.axes.patches) == 1
        assert [t.get_text() for t in canvas.axes.get_legend().get_texts()] == ["Data", "Fit range"]
        assert (canvas.axes.get_xlabel(), canvas.axes.get_ylabel()) == ("Spectral axis", "Intensity")

    @pytest.mark.parametrize("start, end", [(None, None), (120.0, None), (None, 180.0)])
    def test_without_a_complete_range_nothing_is_shaded(self, canvas, start, end):
        canvas.plot_spectrum(AXIS, SPECTRUM, start, end)

        assert len(canvas.axes.patches) == 0

    def test_seed_markers_are_numbered_and_coloured_in_turn(self, canvas):
        centers = list(range(110, 110 + 10 * (len(SEED_COLORS) + 1), 10))
        canvas.plot_spectrum(AXIS, SPECTRUM)

        canvas.draw_seed_markers(centers)

        seeds = [line for line in canvas.axes.lines if line.get_label().startswith("Seed")]
        assert [line.get_label() for line in seeds] == [f"Seed {i + 1}" for i in range(len(centers))]
        assert seeds[0].get_color() == SEED_COLORS[0] and seeds[-1].get_color() == SEED_COLORS[0]
        assert [t.get_text() for t in canvas.axes.texts] == [str(i + 1) for i in range(len(centers))]
        assert len(canvas._seed_markers) == len(centers)

    def test_redrawing_the_markers_replaces_the_dashed_lines(self, canvas):
        canvas.plot_spectrum(AXIS, SPECTRUM)
        canvas.draw_seed_markers([110.0, 120.0])

        canvas.draw_seed_markers([130.0])

        seeds = [line for line in canvas.axes.lines if line.get_label().startswith("Seed")]
        assert [list(line.get_xdata()) for line in seeds] == [[130.0, 130.0]]

    def test_old_number_labels_are_removed_when_the_markers_are_redrawn(self, canvas):
        canvas.plot_spectrum(AXIS, SPECTRUM)
        canvas.draw_seed_markers([110.0, 120.0])

        canvas.draw_seed_markers([130.0])

        assert [t.get_text() for t in canvas.axes.texts] == ["1"]

    def test_every_redraw_leaves_one_number_per_marker(self, canvas):
        canvas.plot_spectrum(AXIS, SPECTRUM)
        canvas.draw_seed_markers([110.0, 120.0, 130.0])

        canvas.draw_seed_markers([115.0, 125.0])

        assert [t.get_text() for t in canvas.axes.texts] == ["1", "2"]

    def test_no_centres_leave_no_numbers_or_markers(self, canvas):
        canvas.plot_spectrum(AXIS, SPECTRUM)
        canvas.draw_seed_markers([110.0, 120.0])

        canvas.draw_seed_markers([])

        assert list(canvas.axes.texts) == [] and [line for line in canvas.axes.lines if line.get_label().startswith("Seed")] == []

    def test_each_number_sits_at_its_marker(self, canvas):
        canvas.plot_spectrum(AXIS, SPECTRUM)

        canvas.draw_seed_markers([110.0, 120.0])

        assert [t.xy[0] for t in canvas.axes.texts] == [110.0, 120.0]

    def test_redrawing_the_spectrum_does_not_leave_stale_numbers(self, canvas):
        canvas.plot_spectrum(AXIS, SPECTRUM)
        canvas.draw_seed_markers([110.0, 120.0])
        canvas.plot_spectrum(AXIS, SPECTRUM)

        canvas.draw_seed_markers([130.0])

        assert [t.get_text() for t in canvas.axes.texts] == ["1"]

    def test_a_fit_shows_data_total_components_and_baseline(self, canvas):
        result = fake_result()

        canvas.plot_fit(result)

        assert labels(canvas.axes) == ["Data", "Total fit", "Peak 1", "Peak 2", "Baseline"]
        assert canvas.axes.get_title() == "Representative fit \u2014 R\u00b2 = 0.9877"
        assert canvas.axes.lines[2].get_color() == SEED_COLORS[0] and canvas.axes.lines[3].get_color() == SEED_COLORS[1]

    def test_every_drawing_applies_the_stored_view_first(self, canvas):
        calls = []
        canvas.view_hook = lambda: calls.append(True)

        canvas.plot_spectrum(AXIS, SPECTRUM)
        canvas.draw_seed_markers([120.0])
        canvas.plot_fit(fake_result())

        assert calls == [True, True, True]


def fake_result(r_squared=0.98768, components=None, errors="default"):
    if components is None:
        components = [SimpleNamespace(name="Peak 1", model="Lorentzian", center=150.0, fwhm=5.0, amplitude=2.0, mixing=0.5)]

    return SimpleNamespace(
        x=AXIS, y=SPECTRUM, total_fit=SPECTRUM * 0.9,
        component_curves={"Peak 1": SPECTRUM * 0.5, "Peak 2": SPECTRUM * 0.2}, baseline=np.zeros(AXIS.size),
        r_squared=r_squared, components=components,
        component_errors=[{"center": 0.1, "fwhm": 0.2, "amplitude": 0.05}] if errors == "default" else errors,
    )


class TestWorker:
    @pytest.fixture(autouse=True)
    def _application(self, qapp):
        return qapp

    def test_the_settings_are_copied_and_defaulted(self):
        settings = {"maximum_fev": 10}

        worker = DeconvolutionWorker("s", "c", True, ["component"], 1.0, 2.0, baseline_mode=3, fit_settings=settings, row_limit=25)
        settings["maximum_fev"] = 99

        assert worker.fit_settings == {"maximum_fev": 10} and worker.baseline_mode == "3" and worker.row_limit == 25
        assert (worker.roi_start, worker.roi_end, worker.is_calibrated) == (1.0, 2.0, True)
        assert DeconvolutionWorker("s", "c", False, []).fit_settings == {}

    def test_running_fits_the_grid_and_announces_the_maps(self, monkeypatch):
        calls = []
        cancel_flags = []

        def fit(context, components, **kwargs):
            calls.append((context, components, kwargs))
            cancel_flags.append(kwargs["cancel_check"]())
            kwargs["progress_callback"](1, 1)

            return ["map"], ["label"]

        monkeypatch.setattr(two_d_deconvolution, "fit_full_grid", fit)
        worker = DeconvolutionWorker("spectral", "calibrated", True, ["component"], 1.0, 2.0, "Linear", {"a": 1}, 25)
        completed, progress, failed = record(worker.completed), record(worker.progress_changed), record(worker.failed)

        worker.run()

        context, components, kwargs = calls[0]
        assert (context.spectral_dataset, context.calibrated_dataset, context.is_calibrated) == ("spectral", "calibrated", True)
        assert components == ["component"]
        assert (kwargs["roi_start"], kwargs["roi_end"], kwargs["baseline_mode"]) == (1.0, 2.0, "Linear")
        assert kwargs["fit_settings"] == {"a": 1} and kwargs["row_limit"] == 25
        assert completed == [(["map"], ["label"])] and progress == [(1, 1)] and failed == [] and cancel_flags == [False]

    def test_a_cancel_request_is_seen_by_the_fit(self, monkeypatch):
        seen = []
        monkeypatch.setattr(two_d_deconvolution, "fit_full_grid", lambda context, components, **kw: seen.append(kw["cancel_check"]()) or ([], []))
        worker = DeconvolutionWorker("s", "c", False, [])

        worker.request_cancel()
        worker.run()

        assert seen == [True]

    def test_a_failure_is_reported_instead_of_raised(self, monkeypatch):
        def fit(*args, **kwargs):
            raise RuntimeError("no convergence")

        monkeypatch.setattr(two_d_deconvolution, "fit_full_grid", fit)
        worker = DeconvolutionWorker("s", "c", False, [])
        completed, failed = record(worker.completed), record(worker.failed)

        worker.run()

        assert failed == [("no convergence",)] and completed == []

    def test_progress_is_throttled_for_large_grids(self):
        worker = DeconvolutionWorker("s", "c", False, [])
        progress = record(worker.progress_changed)

        for done in range(1, 13):
            worker._emit_progress(done, 1000)

        worker._emit_progress(1000, 1000)

        assert progress == [(5, 1000), (10, 1000), (1000, 1000)]

    def test_small_grids_report_every_pixel(self):
        worker = DeconvolutionWorker("s", "c", False, [])
        progress = record(worker.progress_changed)

        for done in range(1, 4):
            worker._emit_progress(done, 10)

        assert progress == [(1, 10), (2, 10), (3, 10)]


class FakeSignal:
    def __init__(self):
        self.slots = []

    def connect(self, slot):
        self.slots.append(slot)


class FakeWorker:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.progress_changed, self.completed, self.failed = FakeSignal(), FakeSignal(), FakeSignal()
        self.started, self.cancelled = False, False
        FakeWorker.instances.append(self)

    def request_cancel(self):
        self.cancelled = True

    def start(self):
        self.started = True


class FakeProgress:
    instances = []

    def __init__(self, label, cancel, minimum, maximum, parent):
        self.args = (label, cancel, minimum, maximum, parent)
        self.canceled = FakeSignal()
        self.current = 0
        self.calls = []
        FakeProgress.instances.append(self)

    def value(self):
        return self.current

    def setValue(self, value):
        self.current = value
        self.calls.append(("setValue", value))

    def close(self):
        self.calls.append("close")

    def deleteLater(self):
        self.calls.append("deleteLater")

    def show(self):
        self.calls.append("show")

    def setWindowTitle(self, title):
        self.title = title

    def setWindowModality(self, modality):
        pass

    def setMinimumDuration(self, milliseconds):
        pass

    def setAutoClose(self, value):
        pass

    def setAutoReset(self, value):
        pass


class FakeBox:
    calls = []

    @staticmethod
    def warning(*args):
        FakeBox.calls.append(("warning",) + args)

    @staticmethod
    def critical(*args):
        FakeBox.calls.append(("critical",) + args)


@pytest.fixture
def make_window(qtbot, monkeypatch):
    FakeWorker.instances, FakeProgress.instances, FakeBox.calls = [], [], []
    monkeypatch.setattr(module, "DeconvolutionWorker", FakeWorker)
    monkeypatch.setattr(module, "QProgressDialog", FakeProgress)
    monkeypatch.setattr(module, "QMessageBox", FakeBox)

    def make(roi=(None, None), calibrated_axis=False):
        window = DeconvolutionWindow("spectral", "calibrated", True, AXIS, SPECTRUM, roi[0], roi[1], calibrated_axis)
        qtbot.addWidget(window)

        return window

    return make


@pytest.fixture
def window(make_window):
    return make_window()


def cell(window, row, column):
    return window.table.item(row, column).text()


def button(window, text):
    return next(b for b in window.findChildren(QPushButton) if b.text() == text)


class TestInitialState:
    def test_title_status_and_controls(self, window):
        assert window.windowTitle() == "Deconvolution" and window.status_label.text() == "Axis: raw"
        assert window.table.columnCount() == 18 and window.table.rowCount() == 1
        assert [window.table.horizontalHeaderItem(i).text() for i in (0, 1, 2, 3, 4, 14)] == ["Name", "Model", "Center", "FWHM", "Amplitude", "Mixing"]
        assert [window.baseline_combo.itemText(i) for i in range(3)] == ["Constant", "Linear", "Polynomial degree 2"]
        assert [window.labeling_combo.itemData(i) for i in range(2)] == ["track", "left_to_right"]
        assert window.seed_button.isCheckable() and window.seed_button.text() == "Pick Centers on Preview"
        assert not window.quick_validation_check.isChecked() and window.partial_result_label.isHidden()
        assert labels(window.canvas.axes) == ["Data"]

    def test_a_calibrated_axis_is_announced(self, make_window):
        assert make_window(calibrated_axis=True).status_label.text() == "Axis: calibrated"

    def test_the_first_component_covers_the_whole_spectrum(self, window):
        span, height = AXIS.max() - AXIS.min(), SPECTRUM.max() - SPECTRUM.min()

        assert cell(window, 0, window.COLUMN_NAME) == "Peak 1"
        assert float(cell(window, 0, window.COLUMN_CENTER)) == pytest.approx(150.0)
        assert float(cell(window, 0, window.COLUMN_FWHM)) == pytest.approx(span / 20.0)
        assert float(cell(window, 0, window.COLUMN_AMPLITUDE)) == pytest.approx(height, rel=1e-5)
        assert float(cell(window, 0, window.COLUMN_MIN_CENTER)) == pytest.approx(100.0)
        assert float(cell(window, 0, window.COLUMN_MAX_CENTER)) == pytest.approx(200.0)
        assert float(cell(window, 0, window.COLUMN_MIN_FWHM)) == pytest.approx(2.0)
        assert float(cell(window, 0, window.COLUMN_MAX_FWHM)) == pytest.approx(span)
        assert float(cell(window, 0, window.COLUMN_MIN_AMPLITUDE)) == 0.0
        assert float(cell(window, 0, window.COLUMN_MAX_AMPLITUDE)) == pytest.approx(10.0 * height, rel=1e-5)
        assert float(cell(window, 0, window.COLUMN_MIXING)) == pytest.approx(DeconvolutionComponent().mixing)
        assert (float(cell(window, 0, window.COLUMN_MIN_MIXING)), float(cell(window, 0, window.COLUMN_MAX_MIXING))) == (0.0, 1.0)

    def test_the_model_can_be_chosen_and_nothing_is_fixed(self, window):
        combo = window.table.cellWidget(0, window.COLUMN_MODEL)

        assert [combo.itemText(i) for i in range(combo.count())] == list(SUPPORTED_MODELS) and combo.currentText() == "Lorentzian"

        for column in (window.COLUMN_FIX_CENTER, window.COLUMN_FIX_FWHM, window.COLUMN_FIX_AMPLITUDE, window.COLUMN_FIX_MIXING):
            assert isinstance(window.table.cellWidget(0, column), QCheckBox) and not window.table.cellWidget(0, column).isChecked()

    def test_a_fit_range_limits_the_default_component(self, make_window):
        window = make_window(roi=(180.0, 120.0))

        assert float(cell(window, 0, window.COLUMN_CENTER)) == pytest.approx(150.0)
        assert float(cell(window, 0, window.COLUMN_FWHM)) == pytest.approx(3.0)
        assert float(cell(window, 0, window.COLUMN_MIN_CENTER)) == pytest.approx(120.0)
        assert float(cell(window, 0, window.COLUMN_MAX_CENTER)) == pytest.approx(180.0)

    def test_a_tiny_fit_range_is_ignored(self, make_window):
        window = make_window(roi=(150.0, 150.5))

        assert float(cell(window, 0, window.COLUMN_MIN_CENTER)) == pytest.approx(100.0)


class TestComponentTable:
    def test_components_can_be_added_and_numbered(self, window):
        window.add_button.click()

        assert window.table.rowCount() == 2 and cell(window, 1, window.COLUMN_NAME) == "Peak 2"

    def test_the_selected_component_can_be_removed_but_never_the_last(self, window):
        window.add_button.click()
        window.table.setCurrentCell(0, 0)

        window.remove_button.click()

        assert window.table.rowCount() == 1 and cell(window, 0, window.COLUMN_NAME) == "Peak 2"

        window.table.setCurrentCell(0, 0)
        window.remove_button.click()

        assert window.table.rowCount() == 1

    def test_without_a_selection_nothing_is_removed(self, window):
        window.add_button.click()
        window.table.setCurrentCell(-1, -1)

        window.remove_button.click()

        assert window.table.rowCount() == 2

    def test_the_table_is_read_into_components(self, window):
        components = window._read_components()

        assert len(components) == 1 and components[0].name == "Peak 1" and components[0].model == "Lorentzian"
        assert components[0].center == pytest.approx(150.0) and not components[0].fixed_center
        assert components[0].lower_fwhm == pytest.approx(2.0) and components[0].upper_mixing == 1.0

    def test_edited_values_models_and_fixed_flags_are_read_back(self, window):
        window.table.item(0, window.COLUMN_NAME).setText("  Main  ")
        window.table.item(0, window.COLUMN_CENTER).setText("155.5")
        window.table.cellWidget(0, window.COLUMN_MODEL).setCurrentText(SUPPORTED_MODELS[1])
        window.table.cellWidget(0, window.COLUMN_FIX_CENTER).setChecked(True)
        window.table.cellWidget(0, window.COLUMN_FIX_MIXING).setChecked(True)

        component = window._read_components()[0]

        assert (component.name, component.center, component.model) == ("Main", 155.5, SUPPORTED_MODELS[1])
        assert component.fixed_center is True and component.fixed_mixing is True
        assert component.fixed_fwhm is False and component.fixed_amplitude is False

    def test_blank_names_and_unreadable_numbers_fall_back_to_defaults(self, window):
        window.table.item(0, window.COLUMN_NAME).setText("   ")
        for column in (window.COLUMN_CENTER, window.COLUMN_FWHM, window.COLUMN_AMPLITUDE, window.COLUMN_MIN_CENTER, window.COLUMN_MAX_MIXING):
            window.table.item(0, column).setText("abc")

        component = window._read_components()[0]

        assert component.name == "Peak 1" and (component.center, component.fwhm, component.amplitude) == (0.0, 1.0, 1.0)
        assert component.lower_center is None and component.upper_mixing is None

    def test_missing_cells_and_widgets_fall_back_to_defaults(self, window):
        window.table.takeItem(0, window.COLUMN_NAME)
        window.table.takeItem(0, window.COLUMN_MIXING)
        window.table.takeItem(0, window.COLUMN_MIN_FWHM)
        window.table.removeCellWidget(0, window.COLUMN_MODEL)
        window.table.removeCellWidget(0, window.COLUMN_FIX_FWHM)

        component = window._read_components()[0]

        assert component.name == "Peak 1" and component.model == "Lorentzian" and component.fixed_fwhm is False
        assert component.mixing == DeconvolutionComponent().mixing and component.lower_fwhm is None

    def test_the_labeling_rule_follows_the_choice(self, window):
        assert window._labeling_mode() == "track"

        window.labeling_combo.setCurrentIndex(1)

        assert window._labeling_mode() == "left_to_right"


class TestSeedPicking:
    def test_picking_sets_the_center_and_moves_to_the_next_component(self, window):
        window.add_button.click()
        window.table.setCurrentCell(0, 0)

        window._apply_picked_center(123.456789)

        assert cell(window, 0, window.COLUMN_CENTER) == "123.457" and window.table.currentRow() == 1

    def test_the_last_component_stays_selected(self, window):
        window.table.setCurrentCell(0, 0)

        window._apply_picked_center(130.0)

        assert window.table.currentRow() == 0 and cell(window, 0, window.COLUMN_CENTER) == "130"

    def test_without_a_selection_the_first_component_is_used(self, window):
        window.add_button.click()
        window.table.setCurrentCell(-1, -1)

        window._apply_picked_center(140.0)

        assert cell(window, 0, window.COLUMN_CENTER) == "140"

    def test_an_empty_table_gets_a_component_first(self, window):
        window.table.setRowCount(0)

        window._apply_picked_center(160.0)

        assert window.table.rowCount() == 1 and cell(window, 0, window.COLUMN_CENTER) == "160"

    def test_the_markers_show_every_readable_center(self, window):
        window.add_button.click()
        window.add_button.click()
        window.table.item(1, window.COLUMN_CENTER).setText("not a number")
        window.table.takeItem(2, window.COLUMN_CENTER)

        window._refresh_seed_markers()

        assert [list(m.get_xdata()) for m in window.canvas._seed_markers] == [[150.0, 150.0]]

    def test_a_click_on_the_preview_picks_a_center(self, window):
        window.plot_toolbar.point_picked.emit(170.0, 3.0)

        assert cell(window, 0, window.COLUMN_CENTER) == "170"

    def test_the_pick_button_and_the_toolbar_stay_in_step(self, window):
        window.seed_button.setChecked(True)

        assert window.plot_toolbar.mode == "pick"

        window.seed_button.setChecked(False)

        assert window.plot_toolbar.mode == "normal"

        window.plot_toolbar.set_mode("pick")

        assert window.seed_button.isChecked()

        window.plot_toolbar.set_mode("zoom")

        assert not window.seed_button.isChecked()


class TestPlot:
    def test_the_toolbar_reads_the_spectrum(self, window):
        x, y = window._plot_data()

        assert x is window.spectral_axis and y is window.spectrum

    def test_redrawing_shows_the_spectrum_with_the_seed_markers(self, window):
        window._redraw_plot()

        assert labels(window.canvas.axes)[0] == "Data" and len(window.canvas._seed_markers) == 1

    def test_redrawing_after_a_fit_shows_the_fit(self, window):
        window.representative_result = fake_result()

        window._redraw_plot()

        assert "Total fit" in labels(window.canvas.axes)


def summary_lines(window, result):
    return window._format_fit_summary(result).split("\n")


class TestFitSummary:
    def test_values_come_with_their_errors(self, window):
        assert summary_lines(window, fake_result()) == ["Peak 1: C = 150 \u00b1 0.1, W = 5 \u00b1 0.2, A = 2 \u00b1 0.05"]

    def test_pseudo_voigt_components_also_show_the_mixing(self, window):
        component = SimpleNamespace(name="P", model="Pseudo-Voigt", center=1.0, fwhm=2.0, amplitude=3.0, mixing=0.25)
        errors = [{"center": 0.1, "fwhm": 0.1, "amplitude": 0.1, "mixing": 0.02}]

        line = summary_lines(window, fake_result(components=[component], errors=errors))[0]

        assert line.endswith(", M = 0.25 \u00b1 0.02")

    def test_missing_errors_and_values(self, window):
        component = SimpleNamespace(name="P", model="Lorentzian", center=1.0, fwhm=np.nan, amplitude=None, mixing=0.5)

        assert summary_lines(window, fake_result(components=[component], errors=None)) == ["P: C = 1, W = \u2014, A = \u2014"]

    def test_unusable_errors_are_left_out(self, window):
        component = SimpleNamespace(name="P", model="Lorentzian", center=1.0, fwhm=2.0, amplitude=3.0, mixing=0.5)

        line = summary_lines(window, fake_result(components=[component], errors=[{"center": np.nan, "fwhm": None}]))[0]

        assert line == "P: C = 1, W = 2, A = 3"

    def test_every_component_gets_a_line_even_without_errors(self, window):
        components = [SimpleNamespace(name=f"P{i}", model="Lorentzian", center=i, fwhm=1.0, amplitude=1.0, mixing=0.5) for i in range(2)]

        lines = summary_lines(window, fake_result(components=components, errors=[{"center": 0.5}]))

        assert lines[0] == "P0: C = 0 \u00b1 0.5, W = 1, A = 1" and lines[1] == "P1: C = 1, W = 1, A = 1"

    def test_no_components_say_so(self, window):
        assert window._format_fit_summary(SimpleNamespace(component_errors=None, components=[])) == "No fitted components."


class TestRepresentativeFit:
    def test_the_fit_uses_the_table_and_shows_the_result(self, window, monkeypatch):
        calls = []
        result = fake_result()
        monkeypatch.setattr(module, "fit_representative_spectrum", lambda *args, **kwargs: calls.append((args, kwargs)) or result)
        window.baseline_combo.setCurrentText("Linear")
        window.labeling_combo.setCurrentIndex(1)

        window.fit_button.click()

        (args, kwargs), = calls
        assert args[0] is window.spectral_axis and args[1] is window.spectrum and len(args[2]) == 1
        assert kwargs == dict(roi_start=None, roi_end=None, baseline_mode="Linear", labeling="left_to_right")
        assert window.representative_result is result and "Total fit" in labels(window.canvas.axes)
        assert window.status_label.text() == "Representative fit: R\u00b2 = 0.9877"
        assert window.fit_summary_label.text().startswith("Peak 1: C = 150")

    def test_a_failed_fit_is_reported(self, window, monkeypatch):
        def fail(*args, **kwargs):
            raise ValueError("needs more points")

        monkeypatch.setattr(module, "fit_representative_spectrum", fail)

        window.fit_button.click()

        assert FakeBox.calls == [("warning", window, "Deconvolution", "needs more points")] and window.representative_result is None


class TestGenerateMap:
    @pytest.fixture
    def ready(self, window, monkeypatch):
        result = fake_result()
        monkeypatch.setattr(module, "fit_representative_spectrum", lambda *args, **kwargs: result)

        return window

    def test_a_failed_representative_fit_stops_before_the_map(self, window, monkeypatch):
        def fail(*args, **kwargs):
            raise ValueError("bad seeds")

        monkeypatch.setattr(module, "fit_representative_spectrum", fail)

        window.generate_button.click()

        assert FakeWorker.instances == []
        assert FakeBox.calls[0][:3] == ("warning", window, "Deconvolution")
        assert FakeBox.calls[0][3].startswith("The representative fit failed, so the map was not started.") and "bad seeds" in FakeBox.calls[0][3]

    def test_the_map_is_fitted_in_the_background_with_the_representative_components(self, ready):
        ready.generate_button.click()

        worker = FakeWorker.instances[0]
        assert worker.started and worker.kwargs["components"] == list(ready.representative_result.components)
        assert worker.kwargs["spectral_dataset"] == "spectral" and worker.kwargs["calibrated_dataset"] == "calibrated"
        assert worker.kwargs["is_calibrated"] is True and worker.kwargs["row_limit"] is None and worker.kwargs["parent"] is ready
        assert worker.kwargs["fit_settings"] == {"maximum_fev": 4000, "minimum_peak_snr": 3.0, "component_labeling": "track"}
        assert worker.kwargs["baseline_mode"] == "Constant" and (worker.kwargs["roi_start"], worker.kwargs["roi_end"]) == (None, None)
        assert not ready.generate_button.isEnabled() and not ready.fit_button.isEnabled()
        assert ready.status_label.text() == "Representative fit: R\u00b2 = 0.9877. Fitting the map from this model..."

    def test_quick_validation_limits_the_rows(self, ready):
        ready.quick_validation_check.setChecked(True)

        ready.generate_button.click()

        assert FakeWorker.instances[0].kwargs["row_limit"] == 25

    def test_the_progress_dialog_can_cancel_the_worker(self, ready):
        ready.generate_button.click()

        dialog, worker = FakeProgress.instances[0], FakeWorker.instances[0]

        assert dialog.args == ("Fitting deconvolution grid...", "Cancel", 0, 100, ready) and "show" in dialog.calls
        assert dialog.canceled.slots == [worker.request_cancel]
        assert worker.progress_changed.slots == [ready._on_deconvolution_progress]
        assert worker.completed.slots == [ready._on_deconvolution_finished] and worker.failed.slots == [ready._on_deconvolution_failed]

    def test_progress_moves_the_bar_only_when_the_percentage_changes(self, ready):
        ready.generate_button.click()
        dialog = FakeProgress.instances[0]

        ready._on_deconvolution_progress(50, 200)
        ready._on_deconvolution_progress(51, 200)
        ready._on_deconvolution_progress(100, 200)

        assert [call for call in dialog.calls if isinstance(call, tuple)] == [("setValue", 25), ("setValue", 50)]

    def test_progress_without_a_dialog_is_ignored(self, ready):
        ready._progress_dialog = None

        ready._on_deconvolution_progress(1, 2)


def result_map(statuses, **extra):
    return SimpleNamespace(fit_status=np.array(statuses, dtype=object), **extra)


class TestMapFinished:
    @pytest.fixture
    def running(self, window, monkeypatch):
        monkeypatch.setattr(module, "fit_representative_spectrum", lambda *args, **kwargs: fake_result())
        window.generate_button.click()

        return window

    def test_the_summary_counts_the_pixel_states_and_the_maps_are_handed_on(self, running):
        received = record(running.heatmap_requested)
        maps = [result_map([["valid", "valid"], ["skipped", "no_peak"]], screened_pixel_count=0, skipped_pixel_count=0)]

        running._on_deconvolution_finished(maps, ["Peak 1"])

        assert running.status_label.text() == "Deconvolution complete: 2 valid, 1 no peak, 1 skipped, 0 failed."
        assert received == [(maps, ["Peak 1"])] and running.partial_result_label.isHidden()
        assert maps[0].screened_pixel_count == 2 and maps[0].skipped_pixel_count == 1
        assert running.generate_button.isEnabled() and running.fit_button.isEnabled()

    def test_the_progress_dialog_is_closed_and_forgotten(self, running):
        dialog = FakeProgress.instances[0]

        running._on_deconvolution_finished([result_map([["valid"]])], [])

        assert dialog.calls[-3:] == [("setValue", 100), "close", "deleteLater"] and running._progress_dialog is None

    def test_unprocessed_and_failed_pixels_are_counted(self, running):
        maps = [result_map([["failed", "not_processed"], ["valid", "not_processed"]])]

        running._on_deconvolution_finished(maps, [])

        assert running.status_label.text() == "Deconvolution complete: 1 valid, 0 no peak, 0 skipped, 1 failed, 2 not processed."

    def test_a_quick_validation_run_is_marked_as_partial(self, running):
        maps = [result_map([["valid", "valid"]], is_quick_validation=True, validation_row_limit=25, validation_total_rows=80)]

        running._on_deconvolution_finished(maps, [])

        assert not running.partial_result_label.isHidden()
        assert running.partial_result_label.text() == "Partial result: rows 1\u201325 of 80 were fitted. Run the complete map before exporting."
        assert running.status_label.text().startswith("Partial deconvolution: 2 valid")

    def test_without_maps_only_the_hand_over_happens(self, running):
        received = record(running.heatmap_requested)

        running._on_deconvolution_finished([], [])

        assert received == [([], [])]

    def test_a_finished_run_without_a_dialog_still_works(self, window):
        window._progress_dialog = None
        received = record(window.heatmap_requested)

        window._on_deconvolution_finished([result_map([["valid"]])], ["x"])

        assert len(received) == 1

    def test_a_failure_restores_the_controls_and_reports_the_message(self, running):
        dialog = FakeProgress.instances[0]
        running.partial_result_label.setVisible(True)

        running._on_deconvolution_failed("out of memory")

        assert dialog.calls[-2:] == ["close", "deleteLater"] and running._progress_dialog is None
        assert running.generate_button.isEnabled() and running.fit_button.isEnabled() and running.partial_result_label.isHidden()
        assert FakeBox.calls[-1] == ("critical", running, "Deconvolution", "out of memory")

    def test_a_failure_without_a_dialog_still_reports(self, window):
        window._progress_dialog = None

        window._on_deconvolution_failed("boom")

        assert FakeBox.calls == [("critical", window, "Deconvolution", "boom")]


class TestPickedCenterWithoutRows:
    def test_nothing_happens_when_no_row_can_be_added(self, window, monkeypatch):
        refreshes = []
        monkeypatch.setattr(window, "_add_default_component", lambda: None)
        monkeypatch.setattr(window, "_refresh_seed_markers", lambda: refreshes.append(True))
        window.table.setRowCount(0)

        window._apply_picked_center(150.0)

        assert window.table.rowCount() == 0 and refreshes == []
