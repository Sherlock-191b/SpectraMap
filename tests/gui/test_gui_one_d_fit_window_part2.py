# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D fit-results window, second part: component, baseline and export controls, wiring, report text and drawing."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.colors import to_hex
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QLineEdit

from spectramap.gui import one_d_fit_window as module
from spectramap.gui.fill_style import VIEW_COMPONENTS, VIEW_FIT, FillSettings
from spectramap.gui.one_d_fit_window import OneDFitWindow

pytestmark = pytest.mark.gui

DIVIDER = "\u2550" * 51
SECTION = "\u2500" * 51


def items(combo):
    return [combo.itemText(i) for i in range(combo.count())]


def peak(number, center, height, fwhm, area):
    return SimpleNamespace(peak_number=number, center=center, height=height, fwhm=fwhm, area=area)


def fit_result(n=11, **changes):
    values = dict(
        model_name="Gaussian", r_squared=0.98765, rmse=0.0123, aic=-10.5, bic=-8.25,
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


@pytest.fixture
def counted(qtbot, monkeypatch):
    draws = []
    monkeypatch.setattr(OneDFitWindow, "_draw_plot", lambda self, *args: draws.append(args))
    widget = make_window(qtbot)
    draws.clear()
    widget.draws = draws

    return widget


class TestComponentsGroup:
    def test_the_defaults(self, window):
        assert not window.components_visible_check.isChecked() and window.components_visible_check.text() == "Show individual peaks"
        assert items(window.components_color_combo) == ["Automatic Colors", "Blue", "Green", "Purple", "Orange", "Gray", "Black"]
        assert items(window.components_line_style_combo) == ["Dashed", "Solid", "Dash-dot", "Dotted"]
        assert window.components_line_width_spin.value() == 1.4
        assert (window.components_line_width_spin.minimum(), window.components_line_width_spin.maximum()) == (0.1, 10.0)


class TestBaselineResidualGroup:
    def test_the_baseline_defaults(self, window):
        assert window.baseline_visible_check.isChecked() and window.baseline_color_edit.text() == "#E67E22"
        assert items(window.baseline_line_style_combo) == ["Dotted", "Dashed", "Solid", "Dash-dot"]
        assert window.baseline_line_width_spin.value() == 1.4
        assert (window.baseline_line_width_spin.minimum(), window.baseline_line_width_spin.maximum()) == (0.1, 10.0)

    def test_the_residual_defaults(self, window):
        assert not window.residual_check.isChecked() and window.residual_color_edit.text() == "#777777"
        assert items(window.residual_line_style_combo) == ["Dotted", "Dashed", "Solid", "Dash-dot"]
        assert window.residual_line_width_spin.value() == 1.2
        assert (window.residual_check.text(), window.baseline_visible_check.text()) == ("Show residual", "Show fit baseline")

    def test_the_colour_swatches_show_the_defaults(self, window):
        assert "#e67e22" in window.baseline_color_button.styleSheet().lower() and "#777777" in window.residual_color_button.styleSheet()


class TestExportGroup:
    def test_the_dpi_choice_and_buttons(self, window):
        assert (window.export_dpi_spin.minimum(), window.export_dpi_spin.maximum(), window.export_dpi_spin.singleStep()) == (100, 1200, 50)
        assert window.export_dpi_spin.value() == 300
        assert (window.export_figure_button.text(), window.export_csv_button.text()) == ("Export Current Preview...", "Export Fit Data CSV...")

    def test_the_buttons_trigger_their_exports(self, qtbot, monkeypatch):
        calls = []
        monkeypatch.setattr(OneDFitWindow, "_export_current_figure_safely", lambda self: calls.append("figure"))
        monkeypatch.setattr(OneDFitWindow, "_export_fit_csv_safely", lambda self: calls.append("csv"))
        widget = make_window(qtbot)

        widget.export_figure_button.click()
        widget.export_csv_button.click()

        assert calls == ["figure", "csv"]


class TestRedrawWiring:
    def test_each_widget_kind_is_connected_to_a_redraw(self, counted):
        line, combo, spin, check = QLineEdit(), QComboBox(), QDoubleSpinBox(), QCheckBox()
        combo.addItems(["a", "b"])
        counted._connect_redraw_signals([line, combo, spin, check])

        line.setText("x")
        combo.setCurrentText("b")
        spin.setValue(3.0)
        check.setChecked(True)

        assert len(counted.draws) == 4

    def test_other_widgets_are_ignored(self, counted):
        counted._connect_redraw_signals([counted.export_dpi_spin, counted.export_csv_button])

        counted.export_dpi_spin.setValue(600)

        assert counted.draws == []

    @pytest.mark.parametrize("change", [
        lambda w: w.components_visible_check.setChecked(True),
        lambda w: w.components_color_combo.setCurrentText("Blue"),
        lambda w: w.components_line_style_combo.setCurrentText("Solid"),
        lambda w: w.components_line_width_spin.setValue(3.0),
        lambda w: w.baseline_visible_check.setChecked(False),
        lambda w: w.baseline_color_edit.setText("#00ff00"),
        lambda w: w.baseline_line_style_combo.setCurrentText("Solid"),
        lambda w: w.baseline_line_width_spin.setValue(3.0),
        lambda w: w.residual_check.setChecked(True),
        lambda w: w.residual_color_edit.setText("#00ff00"),
        lambda w: w.residual_line_style_combo.setCurrentText("Solid"),
        lambda w: w.residual_line_width_spin.setValue(3.0),
    ], ids=[str(i) for i in range(12)])
    def test_the_component_baseline_and_residual_controls_redraw(self, counted, change):
        change(counted)

        assert len(counted.draws) >= 1


class TestResultsPanel:
    def test_the_report_is_shown_read_only(self, window):
        assert window.fit_report_text.isReadOnly() and window.fit_report_text.toPlainText() == window._build_fit_report()
        assert window.fit_report_text.lineWrapMode() == window.fit_report_text.LineWrapMode.NoWrap
        assert window.copy_results_button.text() == "Copy Results to Clipboard" and window.copy_results_button.property("primary") is True

    def test_copying_puts_the_report_on_the_clipboard(self, window):
        QApplication.clipboard().setText("before")

        window.copy_results_button.click()

        assert QApplication.clipboard().text() == window._build_fit_report() and window.copy_results_button.text() == "Copied"
        assert window.statusBar().currentMessage() == "Fit results copied to clipboard."


class TestFitReport:
    def lines(self, window):
        return window._build_fit_report().split("\n")

    def test_the_report_is_framed_and_summarised(self, window):
        lines = self.lines(window)

        assert lines[:4] == [DIVIDER, "FIT RESULTS", DIVIDER, ""] and lines[-2:] == ["", DIVIDER]
        assert "Selected Region: 100 \u2013 200 cm-1" in lines and "Data Points: 11" in lines and "Baseline: None" in lines
        assert "Peak Model: Gaussian" in lines and f"Overall Fit R\u00b2: 0.9877" in lines
        assert "RMSE: 0.0123" in lines and "AIC: -10.5" in lines and "BIC: -8.25" in lines

    def test_each_peak_has_its_own_section(self, window):
        lines = self.lines(window)

        start = lines.index("Peak 1")
        assert lines[start - 1] == SECTION and lines[start + 1] == SECTION
        assert lines[start + 2:start + 5] == ["Position:  150 cm-1", "Height:    5 counts", "FWHM:      12 cm-1"]
        assert lines[start + 5] == "Area:      60 counts\u00b7cm-1" and lines[start + 6].startswith("Equation:  Gaussian: y = 5")
        assert "Peak 2" in lines and "Position:  175 cm-1" in lines

    def test_a_selected_roi_defines_the_region(self, real):
        window = real(roi_bounds=(110, 190))

        assert "Selected Region: 110 \u2013 190 cm-1" in window._build_fit_report()

    def test_the_baseline_mode_is_reported(self, real):
        assert "Baseline: Linear" in real(baseline_mode="Linear")._build_fit_report().split("\n")

    def test_an_empty_baseline_mode_reads_none(self, real):
        window = real()
        window.baseline_mode = ""

        assert "Baseline: None" in window._build_fit_report().split("\n")

    def test_missing_statistics_are_left_out(self, real):
        window = real(fit_result=fit_result(rmse=None, aic=None, bic=None))

        text = window._build_fit_report()

        assert "RMSE" not in text and "AIC" not in text and "BIC" not in text

    def test_missing_model_and_r_squared_are_unavailable(self, real):
        window = real(fit_result=fit_result(model_name="", r_squared=None))

        lines = window._build_fit_report().split("\n")

        assert "Peak Model: Unavailable" in lines and f"Overall Fit R\u00b2: Unavailable" in lines

    def test_missing_peak_values_are_unavailable(self, real):
        window = real(fit_result=fit_result(peak_results=[peak(1, 150.0, None, float("nan"), None)]))

        lines = window._build_fit_report().split("\n")

        assert "Height:    Unavailable counts" in lines and "FWHM:      Unavailable cm-1" in lines

    def test_warnings_and_the_error_message_are_listed(self, real):
        window = real(fit_result=fit_result(warnings=["Peak 2 is narrow"], error_message="Covariance estimate failed"))

        lines = window._build_fit_report().split("\n")

        start = lines.index("Warnings")
        assert lines[start - 1] == SECTION and lines[start + 1] == SECTION
        assert lines[start + 2:start + 4] == ["\u2022 Peak 2 is narrow", "\u2022 Covariance estimate failed"]

    def test_without_warnings_there_is_no_warning_section(self, window):
        assert "Warnings" not in self.lines(window)

    def test_a_report_without_peaks_has_no_peak_sections(self, real):
        window = real(fit_result=fit_result(peak_results=[]))

        assert not any(line.startswith("Peak ") and line != "Peak Model: Gaussian" for line in window._build_fit_report().split("\n"))


class TestReportHelpers:
    @pytest.mark.parametrize("value, text", [
        (None, "Unavailable"), ("abc", "Unavailable"), (float("nan"), "Unavailable"), (float("inf"), "Unavailable"),
        (1234.56789, "1234.57"), (0.000012345678, "1.23457e-05"), (5, "5"), ("2.5", "2.5"),
    ])
    def test_numbers_use_six_significant_digits(self, value, text):
        assert OneDFitWindow._format_number(value) == text

    @pytest.mark.parametrize("value, text", [(0.98765, "0.9877"), (1, "1.0000"), (None, "Unavailable"), (float("nan"), "Unavailable"), ("x", "Unavailable")])
    def test_fixed_decimals(self, value, text):
        assert OneDFitWindow._format_fixed(value, 4) == text

    def test_units_get_a_leading_space_only_when_present(self):
        assert OneDFitWindow._with_unit("") == "" and OneDFitWindow._with_unit("nm") == " nm"

    @pytest.mark.parametrize("x_unit, y_unit, text", [
        ("cm-1", "counts", " counts\u00b7cm-1"), ("", "counts", " counts\u00b7X"), ("cm-1", "", " Y\u00b7cm-1"), ("", "", ""),
    ])
    def test_the_area_unit_combines_both_axes(self, x_unit, y_unit, text):
        assert OneDFitWindow._area_unit(x_unit, y_unit) == text

    @pytest.mark.parametrize("explicit, label, unit", [
        (" nm ", "Raman shift (cm\u207b\u00b9)", "nm"),
        ("", "Raman shift (cm\u207b\u00b9)", "cm\u207b\u00b9"),
        ("", "Raman shift (cm$^{-1}$)", "cm\u207b\u00b9"),
        ("", "Intensity (counts/s)", "counts/s"),
        ("", "Intensity (counts)", "counts"),
        ("", "Intensity (a.u.)", "a.u."),
        ("", "Photon energy (eV)", "eV"),
        ("", "Distance (\u00b5m)", "\u00b5m"),
        ("", "Wavelength (nm)", "nm"),
        ("", "Transmittance (%)", "%"),
        ("", "Normalized intensity", ""),
    ])
    def test_the_report_unit_comes_from_the_unit_or_the_label(self, explicit, label, unit):
        assert OneDFitWindow._report_unit(explicit, label) == unit

    def test_millielectronvolt_labels_report_mev(self):
        assert OneDFitWindow._report_unit("", "Energy (meV)") == "meV"

    @pytest.mark.parametrize("label, unit", [("Energy (meV)", "meV"), ("Gap / meV", "meV"), ("Energy (eV)", "eV"), ("Energy [eV]", "eV")])
    def test_electronvolt_labels_keep_their_prefix(self, label, unit):
        assert OneDFitWindow._report_unit("", label) == unit

    def test_the_region_uses_the_data_range_without_an_roi(self, window):
        assert window._format_region("nm") == "100 \u2013 200 nm"

    def test_the_region_uses_the_roi_when_there_is_one(self, real):
        assert real(roi_bounds=(120, 180))._format_region("") == "120 \u2013 180"

    def test_an_empty_region_is_unavailable(self, window):
        window.x_values = np.array([])

        assert window._format_region("nm") == "Unavailable"

    def equation(self, window, model, **peak_values):
        window.fit_result = fit_result(model_name=model)

        return window._peak_equation(peak(1, 150.0, peak_values.get("height", 5.0), peak_values.get("fwhm", 12.0), 60.0))

    def test_the_gaussian_equation(self, window):
        text = self.equation(window, "Gaussian")

        assert text.startswith("Gaussian: y = 5") and "150" in text and "12" in text

    def test_the_lorentzian_equation_uses_the_half_width(self, window):
        text = self.equation(window, "Lorentzian", fwhm=12.0)

        assert text.startswith("Lorentzian: y = 5") and "(6" in text

    def test_the_lorentzian_equation_without_a_width(self, window):
        assert "Unavailable" in self.equation(window, "Lorentzian", fwhm=None)

    def test_the_pseudo_voigt_equation(self, window):
        text = self.equation(window, "Pseudo-Voigt")

        assert text.startswith("Pseudo-Voigt: y = 5") and "0.5" in text

    @pytest.mark.parametrize("model, text", [("Custom", "Custom: equation unavailable"), ("", "Peak: equation unavailable")])
    def test_unknown_models_have_no_equation(self, window, model, text):
        assert self.equation(window, model) == text


class TestFillSettingsAndLayers:
    def test_the_settings_come_from_the_fill_controls(self, window):
        assert window._fill_settings() == window.fill_controls.settings()

    def test_without_fill_controls_the_fit_view_is_used(self, window):
        del window.fill_controls

        assert window._fill_settings() == FillSettings(view=VIEW_FIT)

    @pytest.fixture
    def fills(self, window, monkeypatch):
        calls = []
        monkeypatch.setattr(module, "draw_peak_fill", lambda *args, **kwargs: calls.append((args, kwargs)))
        window.fill_calls = calls

        return window

    def test_with_fills_off_nothing_is_drawn(self, fills):
        fills._draw_fill_layers(replace(fills._fill_settings(), mode="Off"))

        assert fills.fill_calls == []

    def test_the_total_and_components_are_passed_on(self, fills):
        fills.components_visible_check.setChecked(True)
        settings = replace(fills._fill_settings(), mode="Total fit")

        fills._draw_fill_layers(settings)

        (axes, x_values, baseline, components, colors), kwargs = fills.fill_calls[0]
        assert axes is fills.axes and x_values is fills.x_values and baseline.shape == (11,)
        assert len(components) == 2 and len(colors) == 2 and kwargs["settings"] is settings
        assert kwargs["total_curve"].shape == (11,) and to_hex(kwargs["total_color"]).lower() == "#d62728"

    def test_hidden_parts_are_left_out(self, fills):
        fills.total_fit_visible_check.setChecked(False)
        fills.fit_result.baseline_curve = None

        fills._draw_fill_layers(replace(fills._fill_settings(), mode="Total fit"))

        (axes, x_values, baseline, components, colors), kwargs = fills.fill_calls[0]
        assert kwargs["total_curve"] is None and baseline is None and components == [] and colors == []

    def test_curves_of_the_wrong_length_are_skipped(self, fills):
        fills.components_visible_check.setChecked(True)
        fills.fit_result.component_curves = [np.full(11, 1.0), np.full(4, 1.0)]

        fills._draw_fill_layers(replace(fills._fill_settings(), mode="Total fit"))

        assert len(fills.fill_calls[0][0][3]) == 1


class TestDrawing:
    def labels(self, window):
        return [line.get_label() for line in window.axes.get_lines() if not line.get_label().startswith("_")]

    def line(self, window, label):
        return next(line for line in window.axes.get_lines() if line.get_label() == label)

    def test_the_data_and_total_fit_are_drawn_by_default(self, plain):
        assert self.labels(plain) == ["Data", "Total Fit"]

    def test_the_data_style_follows_the_controls(self, plain):
        plain.data_color_edit.setText("#ff0000")
        plain.data_marker_size_spin.setValue(7.0)
        plain.data_line_width_spin.setValue(2.5)
        plain.data_line_style_combo.setCurrentText("Dashed")

        line = self.line(plain, "Data")

        assert to_hex(line.get_color()) == "#ff0000" and line.get_markersize() == 7.0 and line.get_linewidth() == 2.5
        assert line.get_linestyle() == "--"

    def test_the_data_line_can_be_switched_off(self, plain):
        plain.data_line_check.setChecked(False)

        assert self.line(plain, "Data").get_linestyle() == "None"

    def test_an_invalid_colour_falls_back_to_the_default(self, plain):
        plain.data_color_edit.setText("not a colour")

        assert to_hex(self.line(plain, "Data").get_color()) == "#120601"

    @pytest.mark.parametrize("text", ["#12", "#12345", "red green", "#GGGGGG"])
    def test_a_half_typed_colour_keeps_the_default(self, plain, text):
        plain.data_color_edit.setText(text)

        assert to_hex(self.line(plain, "Data").get_color()) == "#120601"

    def test_a_colour_name_is_used(self, plain):
        plain.data_color_edit.setText("red")

        assert to_hex(self.line(plain, "Data").get_color()) == "#ff0000"

    def test_spaces_around_a_colour_are_ignored(self, plain):
        plain.data_color_edit.setText("  #336699  ")

        assert to_hex(self.line(plain, "Data").get_color()) == "#336699"

    def test_an_empty_colour_uses_the_default(self, plain):
        plain.data_color_edit.setText("")

        assert to_hex(self.line(plain, "Data").get_color()) == "#120601"

    def test_the_data_can_be_hidden(self, plain):
        plain.data_visible_check.setChecked(False)

        assert self.labels(plain) == ["Total Fit"]

    def test_the_total_fit_can_be_styled_and_hidden(self, plain):
        plain.total_fit_color_edit.setText("#0000ff")
        plain.total_fit_line_width_spin.setValue(3.0)
        line = self.line(plain, "Total Fit")

        assert to_hex(line.get_color()) == "#0000ff" and line.get_linewidth() == 3.0

        plain.total_fit_visible_check.setChecked(False)

        assert self.labels(plain) == ["Data"]

    def test_a_total_curve_of_the_wrong_length_is_not_drawn(self, real):
        window = real(fit_result=fit_result(total_fitted_curve=np.zeros(4), baseline_curve=None))

        assert self.labels(window) == ["Data"]

    def test_the_peaks_are_drawn_in_the_components_view(self, plain):
        plain.fill_controls.set_view(VIEW_COMPONENTS)
        plain.components_visible_check.setChecked(True)
        plain.components_line_width_spin.setValue(2.0)

        peaks = [line for line in plain.axes.get_lines() if line.get_label().startswith("Peak")]

        assert [line.get_label() for line in peaks] == ["Peak 1", "Peak 2"] and all(line.get_linewidth() == 2.0 for line in peaks)


from spectramap.gui.one_d_fit_window import _safe_color


class TestSafeColor:
    @pytest.mark.parametrize("value, expected", [
        ("#336699", "#336699"), ("red", "red"), ("  blue  ", "blue"), ("", "#000000"), ("   ", "#000000"), ("#12", "#000000"),
        ("not a colour", "#000000"), ("#GGGGGG", "#000000"), ("none", "none"), ("NONE", "NONE"),
    ])
    def test_valid_text_is_kept_and_anything_else_falls_back(self, value, expected):
        assert _safe_color(value, "#000000") == expected


class TestSkippedComponents:
    def test_a_component_of_the_wrong_length_is_not_drawn(self, plain, monkeypatch):
        from spectramap.gui import one_d_fit_window as fit_module

        monkeypatch.setattr(fit_module, "shows_components", lambda view: True)
        plain.components_visible_check.setChecked(True)
        plain.fit_result.component_curves = [np.full(11, 1.0), np.full(4, 1.0)]

        plain._draw_plot()

        labels = [line.get_label() for line in plain.axes.get_lines() if not line.get_label().startswith("_")]
        assert "Peak 1" in labels and "Peak 2" not in labels
