# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The overlay window, second part: closing, spectrum and fit cutting, plot refresh, exports and the demo adapter."""

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal

from spectramap.core.constants import OVERLAY_MODE_PIXELS
from spectramap.gui import overlay_window as module
from spectramap.gui.overlay_window import OverlayWindow, _DemoAdapter

pytestmark = pytest.mark.gui

AXIS = np.linspace(100.0, 200.0, 11)
X_LABEL = "Raman shift"
Y_LABEL = "Intensity (a.u.)"


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))

    return received


def entry(index, visible=True):
    return SimpleNamespace(
        visible=visible, color=f"#aabb{index:02x}", label=f"Pixel {index}", row=index, column=index + 1,
        x_position=index * 10.0, y_position=(index + 1) * 10.0,
    )


class FakeSelection:
    def __init__(self, entries=None, mode=OVERLAY_MODE_PIXELS, legend=False):
        self.entries = list(entries if entries is not None else [])
        self.mode = mode
        self.legend_visible_by_default = legend
        self.needs_large_selection_warning = False

    @property
    def count(self):
        return len(self.entries)

    def visible_entries(self):
        return [item for item in self.entries if item.visible]

    def set_pixels(self, pixels):
        self.entries = [entry(row) for row, *_ in pixels]


class BasicAdapter:
    def physical_position(self, row, column):
        return float(row), float(column)


class FakeDialog(QObject):
    finished = Signal(int)
    instances = []

    def __init__(self, adapter, selection, on_add, parent, line_mode=False, on_line=None):
        super().__init__()
        self.closed = 0
        FakeDialog.instances.append(self)

    def show(self):
        pass

    def close(self):
        self.closed += 1


class FakeFileDialog:
    result = ("", "")
    calls = []

    @staticmethod
    def getSaveFileName(parent, title, default_name, file_filter):
        FakeFileDialog.calls.append((title, default_name, file_filter))

        return FakeFileDialog.result


class FakeMessageBox:
    shown = []

    @staticmethod
    def information(parent, title, message):
        FakeMessageBox.shown.append(("information", title, message))

    @staticmethod
    def critical(parent, title, message):
        FakeMessageBox.shown.append(("critical", title, message))


def default_provider(row, column):
    length = 11 - 4 * row

    return AXIS[:length], np.full(length, 5.0 + row)


@pytest.fixture
def drawing():
    return SimpleNamespace(curves=[], draws=[], fits=[], fit_draws=[])


@pytest.fixture
def make(qtbot, monkeypatch, drawing):
    def prepared_curves(entries, provider, style):
        drawing.curves.append((list(entries), provider, style))

        return [(item, *(np.asarray(values, dtype=float) for values in provider(item.row, item.column))) for item in entries]

    def prepared_fits(entries, spectrum_provider, fit_provider, style):
        drawing.fits.append((list(entries), spectrum_provider, fit_provider, style))

        return "FITS"

    monkeypatch.setattr(module, "prepared_curves", prepared_curves)
    monkeypatch.setattr(module, "draw_overlay", lambda axes, curves, style: drawing.draws.append((axes, curves, style)))
    monkeypatch.setattr(module, "prepared_fits", prepared_fits)
    monkeypatch.setattr(module, "draw_overlay_fits", lambda axes, fits, style, settings: drawing.fit_draws.append((axes, fits, style, settings)))
    monkeypatch.setattr(module, "PixelPickerDialog", FakeDialog)
    monkeypatch.setattr(module, "QFileDialog", FakeFileDialog)
    monkeypatch.setattr(module, "QMessageBox", FakeMessageBox)
    FakeDialog.instances = []
    FakeFileDialog.result, FakeFileDialog.calls, FakeMessageBox.shown = ("", ""), [], []

    def build(selection=None, provider=default_provider, adapter=None, **kwargs):
        selection = selection if selection is not None else FakeSelection([entry(0), entry(1)])
        window = OverlayWindow(selection, provider, x_label=X_LABEL, y_label=Y_LABEL, picker_adapter=adapter, **kwargs)
        qtbot.addWidget(window)
        drawing.curves.clear()
        drawing.draws.clear()
        drawing.fits.clear()
        drawing.fit_draws.clear()

        return window

    return build


@pytest.fixture
def window(make):
    return make()


class TestClosing:
    def test_closing_the_window_closes_an_open_picker(self, make):
        window = make(adapter=BasicAdapter())
        window._open_picker()

        window.close()

        assert FakeDialog.instances[0].closed == 1

    def test_closing_without_a_picker_is_fine(self, window):
        window.close()

        assert window._picker is None

    def test_a_drawn_line_reports_how_many_pixels_it_holds(self, make):
        window = make(FakeSelection())

        assert window._set_line_pixels([(0, 0), (1, 1), (2, 2)]) == 3


class TestPlottedSpectrum:
    def test_without_a_range_provider_the_spectrum_is_unchanged(self, window):
        x_values, y_values = window._plotted_spectrum(0, 1)

        assert x_values.tolist() == AXIS.tolist() and y_values.tolist() == [5.0] * 11

    def test_the_spectrum_is_cut_to_the_fit_range(self, make):
        window = make(range_provider=lambda row, column: (120.0, 160.0))

        x_values, y_values = window._plotted_spectrum(0, 1)

        assert x_values.tolist() == [120.0, 130.0, 140.0, 150.0, 160.0] and y_values.tolist() == [5.0] * 5

    def test_the_range_provider_gets_the_pixel(self, make):
        calls = []
        window = make(range_provider=lambda row, column: calls.append((row, column)) or None)
        calls.clear()

        window._plotted_spectrum(0, 3)

        assert calls == [(0, 3)]

    def test_the_range_can_be_switched_off(self, make):
        window = make(range_provider=lambda row, column: (120.0, 160.0))
        window.data_range_combo.setCurrentText("Entire data")

        x_values, _ = window._plotted_spectrum(0, 1)

        assert x_values.tolist() == AXIS.tolist()

    def test_a_missing_range_leaves_the_spectrum_alone(self, make):
        window = make(range_provider=lambda row, column: None)

        x_values, _ = window._plotted_spectrum(0, 1)

        assert x_values.tolist() == AXIS.tolist()

    def test_a_range_with_fewer_than_two_points_is_ignored(self, make):
        window = make(range_provider=lambda row, column: (121.0, 122.0))

        x_values, _ = window._plotted_spectrum(0, 1)

        assert x_values.tolist() == AXIS.tolist()


def fit_curves():
    return {"x": AXIS, "total": AXIS * 2, "baseline": AXIS * 0 + 1, "components": [AXIS * 3, AXIS * 4]}


class TestPlottedFit:
    def test_without_a_fit_provider_there_is_no_fit(self, window):
        assert window._plotted_fit(0, 1) is None

    def test_a_missing_fit_gives_nothing(self, make):
        assert make(fit_provider=lambda row, column: None)._plotted_fit(0, 1) is None

    def test_without_a_range_the_fit_is_unchanged(self, make):
        fit = fit_curves()
        window = make(fit_provider=lambda row, column: fit)

        assert window._plotted_fit(0, 1) is fit

    def test_the_fit_is_cut_like_the_spectrum(self, make):
        window = make(fit_provider=lambda row, column: fit_curves(), range_provider=lambda row, column: (120.0, 160.0))

        cut = window._plotted_fit(0, 1)

        assert cut["x"].tolist() == [120.0, 130.0, 140.0, 150.0, 160.0] and cut["total"].tolist() == [240.0, 260.0, 280.0, 300.0, 320.0]
        assert cut["baseline"].tolist() == [1.0] * 5 and [part.tolist() for part in cut["components"]] == [[360.0, 390.0, 420.0, 450.0, 480.0], [480.0, 520.0, 560.0, 600.0, 640.0]]

    def test_missing_parts_stay_missing(self, make):
        fit = {"x": AXIS, "total": None, "baseline": None, "components": None}
        window = make(fit_provider=lambda row, column: fit, range_provider=lambda row, column: (120.0, 160.0))

        cut = window._plotted_fit(0, 1)

        assert cut["total"] is None and cut["baseline"] is None and cut["components"] == []

    @pytest.mark.parametrize("bounds", [None, (121.0, 122.0)])
    def test_unusable_ranges_leave_the_fit_alone(self, make, bounds):
        fit = fit_curves()
        window = make(fit_provider=lambda row, column: fit, range_provider=lambda row, column: bounds)

        assert window._plotted_fit(0, 1) is fit

    def test_the_fit_stays_cut_when_the_whole_spectrum_is_shown(self, make):
        fit = fit_curves()
        window = make(fit_provider=lambda row, column: fit, range_provider=lambda row, column: (120.0, 160.0))
        window.data_range_combo.setCurrentText("Entire data")

        assert window._plotted_fit(0, 1)["x"].tolist() == [120.0, 130.0, 140.0, 150.0, 160.0]


class TestInspectAndSignature:
    def test_without_visible_spectra_there_is_nothing_to_inspect(self, make):
        assert make(FakeSelection([entry(0, visible=False)]))._inspect_data() is None

    def test_the_first_visible_spectrum_is_inspected(self, make):
        window = make(FakeSelection([entry(0, visible=False), entry(1)]))

        x_values, y_values = window._inspect_data()

        assert len(x_values) == 7 and y_values.tolist() == [6.0] * 7

    def test_the_signature_describes_what_changes_the_data_range(self, window):
        window.style = window._current_style()
        style = window.style

        assert window._data_signature() == (
            style.normalization, round(style.offset, 6), style.x_min, style.x_max, style.y_min, style.y_max, style.invert_x,
            window.data_range_combo.currentText(), ((0, 1), (1, 2)),
        )

    def test_hidden_spectra_are_not_in_the_signature(self, make):
        window = make(FakeSelection([entry(0), entry(1, visible=False)]))

        assert window._data_signature()[-1] == ((0, 1),)


class TestRefreshPlot:
    @pytest.fixture
    def toolbar(self, window, monkeypatch):
        window.toolbar_calls = []
        monkeypatch.setattr(window.plot_toolbar, "clear_view", lambda: window.toolbar_calls.append("clear"))
        monkeypatch.setattr(window.plot_toolbar, "reapply_view", lambda: window.toolbar_calls.append("reapply"))
        monkeypatch.setattr(window.canvas, "draw_idle", lambda: window.toolbar_calls.append("draw"))

        return window

    def test_nothing_is_drawn_while_a_style_is_loading(self, window, drawing):
        window._loading_style = True

        window.refresh_plot()

        assert drawing.draws == []

    def test_nothing_is_drawn_before_the_style_is_ready(self, window, drawing):
        window._style_ready = False

        window.refresh_plot()

        assert drawing.draws == []

    def test_the_visible_spectra_are_drawn_with_the_current_style(self, make, drawing):
        window = make(FakeSelection([entry(0), entry(1, visible=False), entry(2)]))
        drawing.curves.clear()
        drawing.draws.clear()
        window.title_edit.setText("A title")

        entries, provider, style = drawing.curves[-1]
        axes, curves, drawn_style = drawing.draws[-1]
        assert [item.row for item in entries] == [0, 2] and provider == window._plotted_spectrum and style is window.style
        assert axes is window.axes and drawn_style is window.style and style.title == "A title" and [item.row for item, _, _ in curves] == [0, 2]

    def test_extra_signal_arguments_are_accepted(self, window, drawing):
        window.refresh_plot(1, 2, 3)

        assert len(drawing.draws) == 1

    def test_the_toolbar_view_is_reapplied_and_the_canvas_refreshed(self, toolbar):
        toolbar.refresh_plot()

        assert toolbar.toolbar_calls[-2:] == ["reapply", "draw"]

    def test_an_unchanged_data_range_keeps_the_view(self, toolbar):
        toolbar.refresh_plot()

        assert "clear" not in toolbar.toolbar_calls

    def test_a_changed_data_range_resets_the_view(self, toolbar):
        toolbar.offset_spin.setValue(0.5)

        assert toolbar.toolbar_calls.count("clear") == 1

    def test_styling_changes_keep_the_view(self, toolbar):
        toolbar.title_edit.setText("Styling only")

        assert "clear" not in toolbar.toolbar_calls

    def test_hiding_a_spectrum_resets_the_view(self, toolbar):
        toolbar.selection.entries[0].visible = False

        toolbar.refresh_plot()

        assert toolbar.toolbar_calls.count("clear") == 1

    def test_without_a_fit_provider_no_fits_are_drawn(self, window, drawing):
        window.refresh_plot()

        assert drawing.fits == [] and drawing.fit_draws == []

    def test_with_a_fit_provider_the_fits_are_drawn_too(self, make, drawing):
        window = make(fit_provider=lambda row, column: None)
        drawing.fits.clear()
        drawing.fit_draws.clear()

        window.refresh_plot()

        entries, spectrum_provider, fit_provider, style = drawing.fits[-1]
        axes, fits, drawn_style, settings = drawing.fit_draws[-1]
        assert [item.row for item in entries] == [0, 1] and spectrum_provider == window._plotted_spectrum and fit_provider == window._plotted_fit
        assert axes is window.axes and fits == "FITS" and drawn_style is window.style and settings == window.fill_controls.settings()


class TestImageExport:
    @pytest.fixture
    def saved(self, window, monkeypatch):
        window.saves, window.error = [], None

        def fake(path, **kwargs):
            window.saves.append((path, kwargs, window.figure.get_size_inches().tolist()))

            if window.error:
                raise window.error

        monkeypatch.setattr(window.figure, "savefig", fake)

        return window

    def test_the_dialog_proposes_a_png(self, saved):
        saved.export_image()

        assert FakeFileDialog.calls == [(
            "Export Overlay Image", "overlay.png", "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;TIFF (*.tif *.tiff);;JPEG (*.jpg *.jpeg)",
        )]

    def test_cancelling_saves_nothing(self, saved):
        saved.export_image()

        assert saved.saves == [] and FakeMessageBox.shown == []

    def test_the_figure_is_saved_with_the_chosen_resolution(self, saved, tmp_path):
        FakeFileDialog.result = (str(tmp_path / "out.png"), "")
        saved.dpi_spin.setValue(450)

        saved.export_image()

        path, kwargs, _ = saved.saves[0]
        assert path == Path(tmp_path / "out.png") and kwargs == {"dpi": 450, "bbox_inches": "tight", "facecolor": saved.figure.get_facecolor()}

    def test_a_missing_extension_becomes_png(self, saved, tmp_path):
        FakeFileDialog.result = (str(tmp_path / "out"), "")

        saved.export_image()

        assert saved.saves[0][0] == Path(tmp_path / "out.png")

    def test_a_chosen_size_applies_only_while_saving(self, saved, tmp_path):
        FakeFileDialog.result = (str(tmp_path / "out.png"), "")
        original = saved.figure.get_size_inches().tolist()
        saved.export_width_spin.setValue(8.0)
        saved.export_height_spin.setValue(6.0)

        saved.export_image()

        assert saved.saves[0][2] == [8.0, 6.0] and saved.figure.get_size_inches().tolist() == original

    def test_half_a_size_is_ignored(self, saved, tmp_path):
        FakeFileDialog.result = (str(tmp_path / "out.png"), "")
        original = saved.figure.get_size_inches().tolist()
        saved.export_width_spin.setValue(8.0)

        saved.export_image()

        assert saved.saves[0][2] == original

    def test_a_write_failure_is_reported_and_the_size_restored(self, saved, tmp_path):
        FakeFileDialog.result = (str(tmp_path / "out.png"), "")
        original = saved.figure.get_size_inches().tolist()
        saved.export_width_spin.setValue(8.0)
        saved.export_height_spin.setValue(6.0)
        saved.error = ValueError("unsupported format")

        saved.export_image()

        assert FakeMessageBox.shown == [("critical", "Export failed", "unsupported format")] and saved.figure.get_size_inches().tolist() == original

    def test_unexpected_errors_still_restore_the_size(self, saved, tmp_path):
        FakeFileDialog.result = (str(tmp_path / "out.png"), "")
        original = saved.figure.get_size_inches().tolist()
        saved.export_width_spin.setValue(8.0)
        saved.export_height_spin.setValue(6.0)
        saved.error = RuntimeError("boom")

        with pytest.raises(RuntimeError):
            saved.export_image()

        assert saved.figure.get_size_inches().tolist() == original

    def test_a_real_image_can_be_written(self, window, tmp_path):
        FakeFileDialog.result = (str(tmp_path / "real.png"), "")

        window.export_image()

        assert (tmp_path / "real.png").stat().st_size > 0 and FakeMessageBox.shown == []


class TestCsvExport:
    def lines(self, path):
        return path.read_text(encoding="utf-8").splitlines()

    def test_without_visible_spectra_nothing_is_exported(self, make):
        window = make(FakeSelection([entry(0, visible=False)]))

        window.export_csv()

        assert FakeMessageBox.shown == [("information", "Nothing to export", "There are no visible spectra.")] and FakeFileDialog.calls == []

    def test_the_dialog_proposes_a_csv(self, window):
        window.export_csv()

        assert FakeFileDialog.calls == [("Export Overlay CSV", "overlay.csv", "CSV Files (*.csv)")] and FakeMessageBox.shown == []

    def test_the_file_starts_with_a_description(self, window, tmp_path):
        FakeFileDialog.result = (str(tmp_path / "out.csv"), "")

        window.export_csv()

        lines = self.lines(tmp_path / "out.csv")
        assert lines[0] == "# Application: SpectraMap" and re.fullmatch(r"# Exported: \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", lines[1])
        assert lines[2] == f"# Overlay mode: {OVERLAY_MODE_PIXELS}" and lines[3] == "# Spectra: 2"
        assert lines[4] == f"# X label: {X_LABEL}" and lines[5] == f"# Y label: {Y_LABEL}" and lines[6] == "# Data shown: Entire data"
        assert lines[7] == f"# Normalization: {window.style.normalization}" and lines[8] == f"# Offset (x height): {window.style.offset:g}"
        assert lines[9] == "# Spectrum 1: Pixel 0 (row 0, column 1, x 0, y 10)" and lines[10] == "# Spectrum 2: Pixel 1 (row 1, column 2, x 10, y 20)"

    def test_the_data_choice_is_reported(self, make, tmp_path):
        window = make(range_provider=lambda row, column: None)
        FakeFileDialog.result = (str(tmp_path / "out.csv"), "")

        window.export_csv()

        assert "# Data shown: ROI" in self.lines(tmp_path / "out.csv")

    def test_each_spectrum_gets_an_x_and_a_y_column(self, window, tmp_path):
        FakeFileDialog.result = (str(tmp_path / "out.csv"), "")

        window.export_csv()

        rows = [line for line in self.lines(tmp_path / "out.csv") if not line.startswith("#")]
        assert rows[0] == "Pixel 0 X,Pixel 0 Y,Pixel 1 X,Pixel 1 Y" and len(rows) == 12
        assert rows[1] == "100.0,5.0,100.0,6.0" and rows[7] == "160.0,5.0,160.0,6.0"

    def test_shorter_spectra_leave_blank_cells(self, window, tmp_path):
        FakeFileDialog.result = (str(tmp_path / "out.csv"), "")

        window.export_csv()

        rows = [line for line in self.lines(tmp_path / "out.csv") if not line.startswith("#")]
        assert rows[8] == "170.0,5.0,," and rows[11] == "200.0,5.0,,"

    def test_hidden_spectra_are_left_out(self, make, tmp_path):
        window = make(FakeSelection([entry(0, visible=False), entry(1)]))
        FakeFileDialog.result = (str(tmp_path / "out.csv"), "")

        window.export_csv()

        lines = self.lines(tmp_path / "out.csv")
        assert "# Spectra: 1" in lines and "Pixel 1 X,Pixel 1 Y" in lines and "Pixel 0 X,Pixel 0 Y" not in lines

    def test_a_wrong_extension_is_replaced(self, window, tmp_path):
        FakeFileDialog.result = (str(tmp_path / "out.txt"), "")

        window.export_csv()

        assert (tmp_path / "out.csv").exists() and not (tmp_path / "out.txt").exists()

    def test_an_upper_case_extension_is_kept(self, window, tmp_path):
        FakeFileDialog.result = (str(tmp_path / "OUT.CSV"), "")

        window.export_csv()

        assert (tmp_path / "OUT.CSV").exists()

    def test_an_unwritable_location_is_reported(self, window, tmp_path):
        FakeFileDialog.result = (str(tmp_path / "missing" / "out.csv"), "")

        window.export_csv()

        assert FakeMessageBox.shown[0][:2] == ("critical", "Export failed")


class TestDemoAdapter:
    def test_the_demo_map_is_reproducible(self):
        assert np.array_equal(_DemoAdapter().image, np.random.default_rng(1).random((8, 8)))

    def test_the_map_is_drawn_over_an_eight_by_eight_grid(self, qtbot):
        from matplotlib.figure import Figure

        axes = Figure().add_subplot(111)

        _DemoAdapter().draw_map(axes)

        assert tuple(axes.images[0].get_extent()) == (0, 8, 8, 0)

    @pytest.mark.parametrize("x, y, pixel", [(3.7, 2.2, (2, 3)), (0.0, 0.0, (0, 0)), (7.99, 7.99, (7, 7)), (8.0, 1.0, None), (1.0, 8.0, None), (9.5, 9.5, None)])
    def test_a_point_maps_to_a_row_and_column(self, x, y, pixel):
        assert _DemoAdapter().pixel_at(x, y) == pixel

    def test_a_pixel_maps_to_its_centre(self):
        assert _DemoAdapter().position_of(2, 3) == (3.5, 2.5)

    def test_the_physical_position_is_column_then_row(self):
        assert _DemoAdapter().physical_position(2, 3) == (3.0, 2.0)

    def test_a_line_gives_the_pixels_along_it(self):
        cells = _DemoAdapter().pixels_on_line(0.5, 0.5, 3.5, 0.5)

        assert cells[0][:2] == (0, 0) and cells[-1][:2] == (0, 3) and all(cell[0] == 0 for cell in cells)
        assert all(len(cell) == 4 and cell[2] == float(cell[1]) and cell[3] == float(cell[0]) for cell in cells)
