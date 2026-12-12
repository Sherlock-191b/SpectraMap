# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D fit-results window, first part: construction, colour pickers and the text, legend, data and total-fit controls.

The drawing method and the not-yet-covered sections (components, baseline and residual, export, results) are replaced by
stand-ins, so these tests only exercise the code that builds the window and wires its controls.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QGroupBox, QWidget

from spectramap.gui import one_d_fit_window as module
from spectramap.gui.fill_style import VIEW_FIT
from spectramap.gui.one_d_controls import X_AXIS_LABEL_PRESETS, Y_AXIS_LABEL_PRESETS
from spectramap.gui.one_d_fit_window import OneDFitWindow
from spectramap.gui.plot_tools import PlotToolbar

pytestmark = pytest.mark.gui


def items(combo):
    return [combo.itemText(i) for i in range(combo.count())]


@pytest.fixture
def build(qtbot, monkeypatch):
    draws = []
    monkeypatch.setattr(OneDFitWindow, "_draw_plot", lambda self, *args: draws.append(args))

    for name in ("_create_components_group", "_create_baseline_residual_group", "_create_export_group"):
        monkeypatch.setattr(OneDFitWindow, name, lambda self: QGroupBox())

    monkeypatch.setattr(OneDFitWindow, "_create_results_panel", lambda self: QWidget())

    def make(**overrides):
        values = dict(
            x_values=np.linspace(100.0, 200.0, 11), y_values=np.linspace(0.0, 10.0, 11), fit_result=SimpleNamespace(),
            x_label="Raman shift", y_label="Intensity", title="Gaussian Fit",
        )
        values.update(overrides)
        window = OneDFitWindow(**values)
        qtbot.addWidget(window)

        return window

    make.draws = draws

    return make


@pytest.fixture
def window(build):
    widget = build()
    build.draws.clear()
    widget.draws = build.draws

    return widget


class TestConstruction:
    def test_the_inputs_are_stored(self, build):
        fit_result = SimpleNamespace(r_squared=0.9)

        window = build(fit_result=fit_result, title=" My title ", x_label="X", y_label="Y")

        assert window.fit_result is fit_result and window.default_title == " My title "
        assert (window.default_x_label, window.default_y_label) == ("X", "Y") and window.windowTitle() == "ROI Peak Fit Results"

    def test_the_arrays_are_flattened_to_floats(self, build):
        window = build(x_values=[[1, 2], [3, 4]], y_values=(5, 6, 7, 8))

        assert window.x_values.tolist() == [1.0, 2.0, 3.0, 4.0] and window.y_values.tolist() == [5.0, 6.0, 7.0, 8.0]
        assert window.x_values.dtype == float

    @pytest.mark.parametrize("bounds, expected", [((190, 110), (110.0, 190.0)), ([1.5, 2.5], (1.5, 2.5)), (None, None)])
    def test_the_roi_bounds_are_ordered_floats(self, build, bounds, expected):
        assert build(roi_bounds=bounds).roi_bounds == expected

    def test_the_text_options_are_stripped(self, build):
        window = build(baseline_mode=" Linear ", x_unit=" cm-1 ", y_unit=" counts ")

        assert (window.baseline_mode, window.x_unit, window.y_unit) == ("Linear", "cm-1", "counts")

    def test_the_defaults_are_empty_options(self, build):
        window = build()

        assert (window.baseline_mode, window.x_unit, window.y_unit, window.roi_bounds) == ("None", "", "", None)

    def test_the_plot_is_drawn_once_on_creation(self, build):
        build()

        assert len(build.draws) >= 1

    def test_the_plot_widgets_exist(self, window):
        assert window.axes in window.figure.axes and window.canvas.figure is window.figure and isinstance(window.plot_toolbar, PlotToolbar)

    def test_the_settings_live_in_a_scroll_area(self, window):
        area = window.settings_scroll_area

        assert area.widget() is window.settings_panel and area.widgetResizable()
        assert area.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        assert area.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded

    def test_the_sections_are_titled(self, window):
        titles = {group.title() for group in window.settings_panel.findChildren(QGroupBox)}

        assert {"Text and Axes", "Legend", "Original Data", "Total Fit"} <= titles

    def test_the_fill_controls_start_in_the_fit_view(self, window):
        assert window.fill_controls.settings().view == VIEW_FIT

    def test_fill_changes_redraw(self, window):
        window.fill_controls.changed.emit()

        assert len(window.draws) == 1


class TestColourPickers:
    def test_a_picker_has_a_text_field_and_a_swatch(self, window):
        container, edit, button = window._create_color_picker("#336699")

        assert edit.text() == "#336699" and button.toolTip() == "Choose color"
        assert "background-color: #336699" in button.styleSheet()

    def test_typing_a_colour_updates_the_swatch(self, window):
        _, edit, button = window._create_color_picker("#336699")

        edit.setText("#00ff00")

        assert "background-color: #00ff00" in button.styleSheet()

    def test_an_invalid_colour_shows_a_white_swatch(self, window):
        _, edit, button = window._create_color_picker("#336699")

        edit.setText("not a colour")

        assert "background-color: #ffffff" in button.styleSheet()

    def test_the_swatch_ignores_surrounding_spaces(self, window):
        container, _edit, button = window._create_color_picker("#336699")

        window._update_color_button(button, "  red  ")

        assert f"background-color: {QColor('red').name()}" in button.styleSheet()

    def test_named_colours_are_shown_as_hex(self, window):
        container, _edit, button = window._create_color_picker("#336699")

        window._update_color_button(button, "blue")

        assert "background-color: #0000ff" in button.styleSheet()

    def test_the_default_colours(self, window):
        assert [e.text() for e in (window.frame_color_edit, window.data_color_edit, window.total_fit_color_edit)] == ["#120601", "#120601", "#D62728"]

    def choose(self, monkeypatch, color):
        asked = []

        def fake(*args, **kwargs):
            asked.append(args)

            return QColor(color)

        monkeypatch.setattr(module.QColorDialog, "getColor", staticmethod(fake))

        return asked

    def test_a_chosen_colour_is_applied_and_redrawn(self, window, monkeypatch):
        asked = self.choose(monkeypatch, "#112233")

        window.frame_color_button.click()

        assert window.frame_color_edit.text() == "#112233" and "background-color: #112233" in window.frame_color_button.styleSheet()
        assert asked[0][0].name() == "#120601" and asked[0][1] is window and asked[0][2] == "Choose Plot Color"
        assert len(window.draws) >= 1

    def test_the_dialog_starts_from_the_current_colour(self, window, monkeypatch):
        asked = self.choose(monkeypatch, "#112233")
        window.total_fit_color_edit.setText("#00aa00")

        window.total_fit_color_button.click()

        assert asked[0][0].name() == "#00aa00"

    def test_an_unusable_current_colour_falls_back_to_the_default(self, window, monkeypatch):
        asked = self.choose(monkeypatch, "#112233")
        window.data_color_edit.setText("nonsense")

        window.data_color_button.click()

        assert asked[0][0].name() == "#120601"

    def test_cancelling_the_dialog_changes_nothing(self, window, monkeypatch):
        self.choose(monkeypatch, "")
        window.draws.clear()

        window.frame_color_button.click()

        assert window.frame_color_edit.text() == "#120601" and window.draws == []


class TestTextAndAxesGroup:
    def test_the_title_and_labels_start_with_the_given_text(self, build):
        window = build(title="Fit title", x_label="Wavelength (nm)", y_label="Custom Y")

        assert window.title_edit.text() == "Fit title"
        assert window.x_label_edit.isEditable() and window.y_label_edit.isEditable()
        assert window.x_label_edit.currentText() == "Wavelength (nm)" and window.y_label_edit.currentText() == "Custom Y"

    def test_the_current_label_is_listed_first_without_duplicates(self, build):
        window = build(x_label="Wavelength (nm)", y_label="Custom Y")

        assert items(window.x_label_edit) == ["Wavelength (nm)"] + [p for p in X_AXIS_LABEL_PRESETS if p != "Wavelength (nm)"]
        assert items(window.y_label_edit) == ["Custom Y"] + Y_AXIS_LABEL_PRESETS

    def test_the_font_and_style_defaults(self, window):
        assert (window.title_font_size_spin.value(), window.x_label_font_size_spin.value(), window.y_label_font_size_spin.value()) == (16, 12, 12)
        assert window.tick_font_size_spin.value() == 10 and window.frame_width_spin.value() == 1.0
        assert window.title_bold_check.isChecked() and not any(
            c.isChecked() for c in (window.title_italic_check, window.axis_label_bold_check, window.tick_bold_check, window.grid_check)
        )

    def test_the_font_ranges(self, window):
        assert (window.title_font_size_spin.minimum(), window.title_font_size_spin.maximum()) == (6, 48)
        assert (window.x_label_font_size_spin.minimum(), window.x_label_font_size_spin.maximum()) == (6, 40)
        assert (window.y_label_font_size_spin.minimum(), window.y_label_font_size_spin.maximum()) == (6, 40)
        assert (window.tick_font_size_spin.minimum(), window.tick_font_size_spin.maximum()) == (6, 32)
        assert (window.frame_width_spin.minimum(), window.frame_width_spin.maximum()) == (0.1, 8.0)

    def test_the_check_box_texts(self, window):
        assert [c.text() for c in (window.title_bold_check, window.title_italic_check, window.axis_label_bold_check, window.tick_bold_check, window.grid_check)] == [
            "Bold title", "Italic title", "Bold X and Y labels", "Bold axis numbers", "Show grid",
        ]

    def test_the_maths_hint_is_shown(self, window):
        assert "Math text supported" in window.mathtext_help_label.text() and window.mathtext_help_label.wordWrap()


class TestLegendDataAndFitGroups:
    def test_the_legend_defaults(self, window):
        assert window.legend_check.isChecked() and not window.legend_bold_check.isChecked() and window.legend_font_size_spin.value() == 9
        assert (window.legend_font_size_spin.minimum(), window.legend_font_size_spin.maximum()) == (6, 30)
        assert items(window.legend_position_combo) == [
            "Best", "Upper Right", "Upper Left", "Lower Right", "Lower Left", "Center Right", "Center Left", "Upper Center", "Lower Center",
        ]

    def test_the_data_defaults(self, window):
        assert window.data_visible_check.isChecked() and window.data_line_check.isChecked()
        assert (window.data_marker_size_spin.value(), window.data_line_width_spin.value()) == (4, 1.2)
        assert (window.data_marker_size_spin.minimum(), window.data_marker_size_spin.maximum()) == (1, 30)
        assert (window.data_line_width_spin.minimum(), window.data_line_width_spin.maximum()) == (0.1, 10.0)
        assert items(window.data_marker_combo) == ["Circle", "Square", "Triangle Up", "Triangle Down", "Diamond", "Plus", "Cross", "No Marker"]
        assert items(window.data_line_style_combo) == ["Dotted", "Dashed", "Dash-dot", "Solid", "No Line"]

    def test_the_total_fit_defaults(self, window):
        assert window.total_fit_visible_check.isChecked() and window.total_fit_line_width_spin.value() == 2.2
        assert (window.total_fit_line_width_spin.minimum(), window.total_fit_line_width_spin.maximum()) == (0.1, 12.0)
        assert items(window.total_fit_line_style_combo) == ["Solid", "Dashed", "Dash-dot", "Dotted"]


REDRAWING_CHANGES = [
    lambda w: w.title_edit.setText("New title"),
    lambda w: w.x_label_edit.setCurrentText("Time (s)"),
    lambda w: w.y_label_edit.setCurrentText("Signal (a.u.)"),
    lambda w: w.title_font_size_spin.setValue(20),
    lambda w: w.title_bold_check.setChecked(False),
    lambda w: w.title_italic_check.setChecked(True),
    lambda w: w.x_label_font_size_spin.setValue(14),
    lambda w: w.y_label_font_size_spin.setValue(14),
    lambda w: w.axis_label_bold_check.setChecked(True),
    lambda w: w.tick_font_size_spin.setValue(12),
    lambda w: w.tick_bold_check.setChecked(True),
    lambda w: w.frame_color_edit.setText("#ff0000"),
    lambda w: w.frame_width_spin.setValue(2.0),
    lambda w: w.grid_check.setChecked(True),
    lambda w: w.legend_check.setChecked(False),
    lambda w: w.legend_position_combo.setCurrentText("Upper Left"),
    lambda w: w.legend_font_size_spin.setValue(12),
    lambda w: w.legend_bold_check.setChecked(True),
    lambda w: w.data_visible_check.setChecked(False),
    lambda w: w.data_marker_combo.setCurrentText("Square"),
    lambda w: w.data_marker_size_spin.setValue(8),
    lambda w: w.data_color_edit.setText("#00ff00"),
    lambda w: w.data_line_check.setChecked(False),
    lambda w: w.data_line_style_combo.setCurrentText("Solid"),
    lambda w: w.data_line_width_spin.setValue(3.0),
    lambda w: w.total_fit_visible_check.setChecked(False),
    lambda w: w.total_fit_color_edit.setText("#0000ff"),
    lambda w: w.total_fit_line_style_combo.setCurrentText("Dashed"),
    lambda w: w.total_fit_line_width_spin.setValue(4.0),
]


class TestLiveRedraw:
    @pytest.mark.parametrize("change", REDRAWING_CHANGES, ids=[str(i) for i in range(len(REDRAWING_CHANGES))])
    def test_every_style_control_redraws_the_plot(self, window, change):
        change(window)

        assert len(window.draws) >= 1
