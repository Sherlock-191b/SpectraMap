# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D fit-results window, last part: baseline and residual drawing, styling, legend, exports and module helpers."""

from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.colors import to_hex
from PySide6.QtWidgets import QLabel

from spectramap.gui import one_d_fit_window as module
from spectramap.gui.one_d_fit_window import OneDFitWindow

pytestmark = pytest.mark.gui

ZERO_LINE = "#999999"


def peak(number, center, height, fwhm, area):
    return SimpleNamespace(peak_number=number, center=center, height=height, fwhm=fwhm, area=area)


def fit_result(n=11, **changes):
    values = dict(
        model_name="Gaussian", r_squared=0.98765, rmse=0.0123, rss=0.5, reduced_chi_squared=1.25, aic=-10.5, bic=-8.25,
        peak_results=[peak(1, 150.0, 5.0, 12.0, 60.0), peak(2, 175.0, 3.0, 8.0, 24.0)], warnings=[], error_message="",
        total_fitted_curve=np.linspace(0.0, 10.0, n), component_curves=[np.full(n, 1.0), np.full(n, 2.0)],
        baseline_curve=np.full(n, 0.5), residual=np.full(n, 0.1),
    )
    values.update(changes)

    return SimpleNamespace(**values)


def make_window(qtbot, **overrides):
    values = dict(
        x_values=np.linspace(100.0, 200.0, 11), y_values=np.linspace(0.0, 10.0, 11), fit_result=fit_result(), x_label="Raman shift",
        y_label="Intensity", title="Gaussian Fit", x_unit="cm-1", y_unit="counts",
    )
    values.update(overrides)
    window = OneDFitWindow(**values)
    qtbot.addWidget(window)

    return window


@pytest.fixture
def real(qtbot):
    return lambda **overrides: make_window(qtbot, **overrides)


@pytest.fixture
def window(qtbot):
    return make_window(qtbot)


@pytest.fixture
def plain(qtbot):
    return make_window(qtbot, fit_result=fit_result(baseline_curve=None))


def labels(window):
    return [line.get_label() for line in window.axes.get_lines() if not line.get_label().startswith("_")]


def line(window, label):
    return next(item for item in window.axes.get_lines() if item.get_label() == label)


def zero_lines(window):
    return [item for item in window.axes.get_lines() if to_hex(item.get_color()) == ZERO_LINE]


class TestBaselineDrawing:
    def test_the_fit_baseline_is_drawn_by_default(self, window):
        assert labels(window) == ["Data", "Total Fit", "Fit Baseline"]

    def test_its_style_follows_the_controls(self, window):
        baseline = line(window, "Fit Baseline")

        assert to_hex(baseline.get_color()) == "#e67e22" and baseline.get_linestyle() == ":" and baseline.get_linewidth() == 1.4

        window.baseline_color_edit.setText("#0000ff")
        window.baseline_line_style_combo.setCurrentText("Solid")
        window.baseline_line_width_spin.setValue(3.0)
        baseline = line(window, "Fit Baseline")

        assert to_hex(baseline.get_color()) == "#0000ff" and baseline.get_linestyle() == "-" and baseline.get_linewidth() == 3.0

    def test_it_can_be_hidden(self, window):
        window.baseline_visible_check.setChecked(False)

        assert "Fit Baseline" not in labels(window)

    def test_a_curve_of_the_wrong_length_is_not_drawn(self, real):
        assert "Fit Baseline" not in labels(real(fit_result=fit_result(baseline_curve=np.zeros(3))))

    def test_a_missing_curve_is_not_drawn(self, plain):
        assert "Fit Baseline" not in labels(plain)


class TestResidualDrawing:
    def test_the_residual_is_hidden_by_default(self, window):
        assert "Residual" not in labels(window) and zero_lines(window) == []

    def test_the_residual_is_drawn_with_a_zero_line(self, window):
        window.residual_check.setChecked(True)

        residual = line(window, "Residual")

        assert to_hex(residual.get_color()) == "#777777" and residual.get_linestyle() == ":" and residual.get_linewidth() == 1.2
        assert len(zero_lines(window)) >= 1

    def test_its_style_follows_the_controls(self, window):
        window.residual_check.setChecked(True)
        window.residual_color_edit.setText("#00aa00")
        window.residual_line_style_combo.setCurrentText("Dashed")
        window.residual_line_width_spin.setValue(2.5)

        residual = line(window, "Residual")

        assert to_hex(residual.get_color()) == "#00aa00" and residual.get_linestyle() == "--" and residual.get_linewidth() == 2.5

    def test_a_residual_of_the_wrong_length_keeps_only_the_zero_line(self, real):
        window = real(fit_result=fit_result(residual=np.zeros(3)))

        window.residual_check.setChecked(True)

        assert "Residual" not in labels(window) and len(zero_lines(window)) == 1

    def test_a_missing_residual_draws_nothing(self, real):
        window = real(fit_result=fit_result(residual=None))

        window.residual_check.setChecked(True)

        assert "Residual" not in labels(window) and zero_lines(window) == []


class TestTextAndFrameDrawing:
    def test_the_default_text(self, plain):
        axes = plain.axes

        assert axes.get_title() == "Gaussian Fit" and axes.get_xlabel() == "Raman shift" and axes.get_ylabel() == "Intensity"
        assert (axes.title.get_fontsize(), axes.title.get_fontweight(), axes.title.get_fontstyle()) == (16.0, "bold", "normal")
        assert (axes.xaxis.label.get_fontsize(), axes.xaxis.label.get_fontweight()) == (12.0, "normal")

    def test_the_title_style_follows_the_controls(self, plain):
        plain.title_edit.setText("New title")
        plain.title_font_size_spin.setValue(20)
        plain.title_bold_check.setChecked(False)
        plain.title_italic_check.setChecked(True)

        title = plain.axes.title

        assert plain.axes.get_title() == "New title" and (title.get_fontsize(), title.get_fontweight(), title.get_fontstyle()) == (20.0, "normal", "italic")

    def test_the_axis_labels_follow_the_controls(self, plain):
        plain.x_label_edit.setCurrentText("  Time (s) ")
        plain.y_label_edit.setCurrentText("Signal (a.u.)")
        plain.x_label_font_size_spin.setValue(14)
        plain.y_label_font_size_spin.setValue(15)
        plain.axis_label_bold_check.setChecked(True)

        axes = plain.axes

        assert axes.get_xlabel() == "Time (s)" and axes.get_ylabel() == "Signal (a.u.)"
        assert (axes.xaxis.label.get_fontsize(), axes.yaxis.label.get_fontsize()) == (14.0, 15.0)
        assert axes.xaxis.label.get_fontweight() == "bold" and axes.yaxis.label.get_fontweight() == "bold"

    def test_maths_text_in_a_bold_title_is_made_bold(self, plain):
        plain.title_edit.setText("Peak at 520 cm$^{-1}$")

        assert plain.axes.get_title() == "Peak at 520 cm$\\mathbf{^{-1}}$"

    def test_an_unbalanced_dollar_sign_is_dropped(self, plain):
        plain.title_edit.setText("costs $5")

        assert plain.axes.get_title() == "costs 5"

    def test_the_tick_labels_follow_the_controls(self, plain):
        plain.tick_font_size_spin.setValue(14)
        plain.tick_bold_check.setChecked(True)

        assert plain.axes.xaxis.get_major_ticks()[0].label1.get_fontsize() == 14.0
        assert all(label.get_fontweight() == "bold" for label in plain.axes.get_xticklabels() + plain.axes.get_yticklabels())

    def test_the_tick_labels_are_normal_weight_by_default(self, plain):
        assert all(label.get_fontweight() == "normal" for label in plain.axes.get_xticklabels())

    def test_the_frame_follows_the_controls(self, plain):
        plain.frame_color_edit.setText("#00ff00")
        plain.frame_width_spin.setValue(2.5)

        for spine in plain.axes.spines.values():
            assert to_hex(spine.get_edgecolor()) == "#00ff00" and spine.get_linewidth() == 2.5

    def test_the_grid_can_be_switched_on(self, plain):
        assert not any(gridline.get_visible() for gridline in plain.axes.get_xgridlines())

        plain.grid_check.setChecked(True)

        assert any(gridline.get_visible() for gridline in plain.axes.get_xgridlines())


class TestLegendDrawing:
    def test_the_legend_lists_the_drawn_curves(self, plain):
        legend = plain.axes.get_legend()

        assert [text.get_text() for text in legend.get_texts()] == ["Data", "Total Fit"] and not legend.get_frame_on()

    def test_the_legend_can_be_hidden(self, plain):
        plain.legend_check.setChecked(False)

        assert plain.axes.get_legend() is None

    def test_without_curves_there_is_no_legend(self, plain):
        plain.data_visible_check.setChecked(False)
        plain.total_fit_visible_check.setChecked(False)

        assert plain.axes.get_legend() is None

    @pytest.mark.parametrize("name, code", [("Best", 0), ("Upper Right", 1), ("Upper Left", 2), ("Lower Left", 3), ("Lower Right", 4), ("Center Left", 6), ("Center Right", 7), ("Lower Center", 8), ("Upper Center", 9)])
    def test_the_position_follows_the_control(self, plain, name, code):
        plain.legend_position_combo.setCurrentText(name)

        assert plain.axes.get_legend()._loc == code

    def test_the_legend_text_follows_the_controls(self, plain):
        plain.legend_font_size_spin.setValue(12)
        plain.legend_bold_check.setChecked(True)

        texts = plain.axes.get_legend().get_texts()

        assert all(text.get_fontsize() == 12.0 and text.get_fontweight() == "bold" for text in texts)


class TestRedrawBehaviour:
    def test_redrawing_replaces_the_curves(self, plain):
        before = len(plain.axes.get_lines())

        plain._draw_plot()
        plain._draw_plot()

        assert len(plain.axes.get_lines()) == before

    def test_the_view_is_reapplied_and_the_canvas_refreshed(self, plain, monkeypatch):
        calls = []
        monkeypatch.setattr(plain.plot_toolbar, "reapply_view", lambda: calls.append("view"))
        monkeypatch.setattr(plain.canvas, "draw_idle", lambda: calls.append("draw"))

        plain._draw_plot()

        assert calls == ["view", "draw"]


class TestResultText:
    @pytest.fixture
    def labelled(self, window):
        window.peak_summary_label, window.statistics_label, window.warning_label = QLabel(), QLabel(), QLabel()

        return window

    def test_the_peaks_and_statistics_are_listed(self, labelled):
        labelled._update_result_text()

        assert labelled.peak_summary_label.text() == "P1: Center=150, Height=5, FWHM=12, Area=60\nP2: Center=175, Height=3, FWHM=8, Area=24"
        assert labelled.statistics_label.text().split("\n") == [
            "R\u00b2: 0.98765", "RSS: 0.5", "RMSE: 0.0123", "Reduced \u03c7\u00b2: 1.25", "AIC: -10.5", "BIC: -8.25",
        ]
        assert labelled.warning_label.text() == "No warnings."

    def test_without_peaks_a_placeholder_is_shown(self, labelled):
        labelled.fit_result.peak_results = []

        labelled._update_result_text()

        assert labelled.peak_summary_label.text() == "No fitted peaks."

    def test_warnings_are_listed_line_by_line(self, labelled):
        labelled.fit_result.warnings = ["first", "second"]

        labelled._update_result_text()

        assert labelled.warning_label.text() == "first\nsecond"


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


@pytest.fixture
def dialogs(monkeypatch):
    FakeFileDialog.result, FakeFileDialog.calls, FakeMessageBox.shown = ("", ""), [], []
    monkeypatch.setattr(module, "QFileDialog", FakeFileDialog)
    monkeypatch.setattr(module, "QMessageBox", FakeMessageBox)

    return SimpleNamespace(files=FakeFileDialog, boxes=FakeMessageBox)


class TestFigureExport:
    @pytest.fixture
    def saved(self, window, monkeypatch):
        calls = []
        window.error = None

        def fake(path, **kwargs):
            calls.append((path, kwargs))

            if window.error:
                raise window.error

        monkeypatch.setattr(window.figure, "savefig", fake)
        window.saved_calls = calls

        return window

    def test_the_dialog_proposes_a_file_name_from_the_title(self, saved, dialogs):
        saved._export_current_figure_safely()

        title, default, file_filter = dialogs.files.calls[0]
        assert title == "Export Fit Figure" and default == "Gaussian_Fit.png"
        assert file_filter == "PNG Image (*.png);;TIFF Image (*.tiff *.tif);;SVG Vector (*.svg);;PDF Document (*.pdf)"

    def test_cancelling_exports_nothing(self, saved, dialogs):
        saved._export_current_figure_safely()

        assert saved.saved_calls == [] and dialogs.boxes.shown == []

    def test_the_figure_is_saved_at_the_chosen_resolution(self, saved, dialogs, tmp_path):
        dialogs.files.result = (str(tmp_path / "plot.png"), "PNG Image (*.png)")
        saved.export_dpi_spin.setValue(600)

        saved._export_current_figure_safely()

        assert saved.saved_calls == [(str(tmp_path / "plot.png"), {"dpi": 600, "bbox_inches": "tight"})]
        assert dialogs.boxes.shown[0][:2] == ("information", "Fit Figure Exported") and str(tmp_path / "plot.png") in dialogs.boxes.shown[0][2]

    def test_a_missing_extension_is_added_from_the_filter(self, saved, dialogs, tmp_path):
        dialogs.files.result = (str(tmp_path / "plot"), "SVG Vector (*.svg)")

        saved._export_current_figure_safely()

        assert saved.saved_calls[0][0] == str(tmp_path / "plot") + ".svg"

    def test_a_failure_is_reported(self, saved, dialogs, tmp_path):
        dialogs.files.result = (str(tmp_path / "plot.png"), "PNG Image (*.png)")
        saved.error = OSError("disk full")

        saved._export_current_figure_safely()

        assert dialogs.boxes.shown == [("critical", "Fit Figure Export Failed", "disk full")]

    def test_a_real_image_can_be_written(self, window, dialogs, tmp_path):
        dialogs.files.result = (str(tmp_path / "real.png"), "PNG Image (*.png)")

        window._export_current_figure_safely()

        assert (tmp_path / "real.png").stat().st_size > 0 and dialogs.boxes.shown[0][0] == "information"


class TestCsvExport:
    def read(self, path):
        return [line.split(",") for line in path.read_text(encoding="utf-8").splitlines()]

    def test_the_dialog_proposes_a_file_name_from_the_title(self, window, dialogs):
        window._export_fit_csv_safely()

        assert dialogs.files.calls == [("Export Fit Data CSV", "Gaussian_Fit_fit.csv", "CSV files (*.csv)")]

    def test_cancelling_writes_nothing(self, window, dialogs):
        window._export_fit_csv_safely()

        assert dialogs.boxes.shown == []

    def test_every_curve_becomes_a_column(self, window, dialogs, tmp_path):
        dialogs.files.result = (str(tmp_path / "fit.csv"), "")

        window._export_fit_csv_safely()

        rows = self.read(tmp_path / "fit.csv")
        assert rows[0] == ["X", "Data", "Total Fit", "Fit Baseline", "Residual", "Peak 1", "Peak 2"] and len(rows) == 12
        assert rows[1] == ["100.0", "0.0", "0.0", "0.5", "0.1", "1.0", "2.0"]
        assert dialogs.boxes.shown[0][:2] == ("information", "Fit Data Exported")

    def test_a_missing_extension_is_added(self, window, dialogs, tmp_path):
        dialogs.files.result = (str(tmp_path / "fit.txt"), "")

        window._export_fit_csv_safely()

        assert (tmp_path / "fit.csv").exists() and not (tmp_path / "fit.txt").exists()

    def test_unmatched_or_missing_curves_become_nan_columns(self, window, dialogs, tmp_path):
        window.fit_result.residual = np.zeros(3)
        window.fit_result.baseline_curve = None
        dialogs.files.result = (str(tmp_path / "fit.csv"), "")

        window._export_fit_csv_safely()

        rows = self.read(tmp_path / "fit.csv")
        assert rows[1][3] == "nan" and rows[1][4] == "nan" and rows[1][2] == "0.0"

    def test_an_unwritable_location_is_reported(self, window, dialogs, tmp_path):
        dialogs.files.result = (str(tmp_path / "missing" / "fit.csv"), "")

        window._export_fit_csv_safely()

        assert dialogs.boxes.shown[0][:2] == ("critical", "Fit Data Export Failed")


class TestModuleHelpers:
    @pytest.mark.parametrize("name, code", [("Solid", "-"), ("Dashed", "--"), ("Dash-dot", "-."), ("Dotted", ":"), ("No Line", "None"), ("Zigzag", "-")])
    def test_line_styles(self, name, code):
        assert module._line_style_code(name) == code

    @pytest.mark.parametrize("name, code", [
        ("Circle", "o"), ("Square", "s"), ("Triangle Up", "^"), ("Triangle Down", "v"), ("Diamond", "D"), ("Plus", "+"), ("Cross", "x"),
        ("No Marker", "None"), ("Star", "o"),
    ])
    def test_markers(self, name, code):
        assert module._marker_code(name) == code

    @pytest.mark.parametrize("name, code", [("Best", "best"), ("Upper Right", "upper right"), ("Lower Center", "lower center"), ("Nowhere", "best")])
    def test_legend_locations(self, name, code):
        assert module._legend_location_code(name) == code

    def test_the_automatic_scheme_has_five_colours(self):
        assert module._component_colors("Automatic Colors") == ["#1F77B4", "#FF7F0E", "#2CA02C", "#9467BD", "#8C564B"]

    @pytest.mark.parametrize("scheme, colour", [("Blue", "#1F77B4"), ("Green", "#2CA02C"), ("Purple", "#9467BD"), ("Orange", "#FF7F0E"), ("Gray", "#666666"), ("Black", "#120601")])
    def test_unified_schemes_use_one_colour(self, scheme, colour):
        assert module._component_colors(scheme) == [colour]

    def test_an_unknown_scheme_is_automatic(self):
        assert module._component_colors("Rainbow") == module._component_colors("Automatic Colors")

    @pytest.mark.parametrize("text, safe", [("cm$^{-1}$", "cm$^{-1}$"), ("plain", "plain"), ("cost $5", "cost 5"), ("$a$ and $b$", "$a$ and $b$"), (5, "5")])
    def test_unbalanced_dollar_signs_are_removed(self, text, safe):
        assert module._safe_mathtext(text) == safe

    @pytest.mark.parametrize("text, bold, result", [
        ("cm$^{-1}$", False, "cm$^{-1}$"),
        ("cm$^{-1}$", True, "cm$\\mathbf{^{-1}}$"),
        ("$a$ and $b$", True, "$\\mathbf{a}$ and $\\mathbf{b}$"),
        ("$ $", True, "$ $"),
        ("plain", True, "plain"),
        ("cost $5", True, "cost 5"),
    ])
    def test_bold_maths_text(self, text, bold, result):
        assert module._apply_mathtext_bold(text, bold) == result

    @pytest.mark.parametrize("value, result", [("#ff0000", "#ff0000"), ("  red ", "red"), ("", "#123456"), ("   ", "#123456")])
    def test_a_colour_is_stripped_and_blank_ones_fall_back(self, value, result):
        assert module._safe_color(value, "#123456") == result

    @pytest.mark.parametrize("title, name", [
        ("Gaussian Fit", "Gaussian_Fit"), ("My Fit (1)", "My_Fit__1"), ("a-b_c", "a-b_c"), ("", "fit_result"), ("   ", "fit_result"), ("***", "fit_result"),
    ])
    def test_file_names_are_made_safe(self, title, name):
        assert module._safe_filename(title) == name

    @pytest.mark.parametrize("path, selected, result", [
        ("a.png", "", "a.png"), ("a.PNG", "", "a.PNG"), ("a.tif", "", "a.tif"), ("a.tiff", "", "a.tiff"), ("a.svg", "", "a.svg"), ("a.pdf", "", "a.pdf"),
        ("a", "TIFF Image (*.tiff *.tif)", "a.tiff"), ("a", "SVG Vector (*.svg)", "a.svg"), ("a", "PDF Document (*.pdf)", "a.pdf"),
        ("a", "PNG Image (*.png)", "a.png"), ("a", "", "a.png"), ("a.jpg", "SVG Vector (*.svg)", "a.jpg.svg"),
    ])
    def test_figure_extensions(self, path, selected, result):
        assert module._ensure_figure_extension(path, selected) == result

    def test_plot_arrays_must_match_the_x_length(self):
        assert module._plot_array_if_matching(None, 3) is None and module._plot_array_if_matching([1, 2], 3) is None
        assert module._plot_array_if_matching([[1, 2, 3]], 3).tolist() == [1.0, 2.0, 3.0]

    def test_export_arrays_are_padded_with_nan(self):
        assert np.all(np.isnan(module._export_array_or_nan(None, 3))) and np.all(np.isnan(module._export_array_or_nan([1, 2], 3)))
        assert module._export_array_or_nan([1, 2, 3], 3).tolist() == [1.0, 2.0, 3.0]

    @pytest.mark.parametrize("value, text", [(None, "\u2014"), (1234.56789, "1234.57"), ("abc", "abc"), (float("nan"), "nan"), (5, "5")])
    def test_values_are_formatted_compactly(self, value, text):
        assert module._format_value(value) == text
