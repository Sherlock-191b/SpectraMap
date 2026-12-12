# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D deconvolution window, first part: construction, plot style defaults, settings, actions and appearance controls."""

import numpy as np
import pytest
from matplotlib.colors import to_hex
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QSplitter

from spectramap.core.constants import DEFAULT_PEAK_DIRECTION, PEAK_DIRECTIONS
from spectramap.gui.one_d_controls import X_AXIS_LABEL_PRESETS, Y_AXIS_LABEL_PRESETS
from spectramap.gui.one_d_deconvolution_window import OneDDeconvolutionWindow

pytestmark = pytest.mark.gui

X_LABEL = "Raman shift (cm-1)"
Y_LABEL = "Intensity (a.u.)"
ROI_TEXT = "ROI: 100 to 200"


def items(combo):
    return [combo.itemText(i) for i in range(combo.count())]


def build(qtbot, x_values=None, y_values=None, **kwargs):
    x_values = np.linspace(100.0, 200.0, 11) if x_values is None else x_values
    y_values = np.linspace(0.0, 10.0, 11) if y_values is None else y_values
    window = OneDDeconvolutionWindow(x_values, y_values, kwargs.get("x_label", X_LABEL), kwargs.get("y_label", Y_LABEL), kwargs.get("roi_text", ROI_TEXT))
    qtbot.addWidget(window)

    return window


@pytest.fixture
def window(qtbot):
    return build(qtbot)


class TestConstruction:
    def test_the_data_is_stored_as_flat_float_arrays(self, qtbot):
        window = build(qtbot, [[1], [2], [3]], [[4], [5], [6]])

        assert window.x_values.tolist() == [1.0, 2.0, 3.0] and window.y_values.tolist() == [4.0, 5.0, 6.0] and window.x_values.dtype == float

    def test_the_labels_are_stored_as_text(self, qtbot):
        window = build(qtbot, x_label=5, y_label=6, roi_text=7)

        assert (window.x_label, window.y_label, window.roi_text) == ("5", "6", "7")

    def test_the_initial_fit_state_is_empty(self, window):
        assert window.current_fit_result is None and window.auto_results == {} and window.recommended_peak_count is None and window.selection_note == ""

    def test_the_window_title(self, window):
        assert window.windowTitle() == "ROI Deconvolution Workbench"

    def test_the_accepted_fit_is_announced(self, window):
        received = []
        window.fit_accepted.connect(received.append)

        window.fit_accepted.emit("fit")

        assert received == ["fit"]

    def test_the_default_plot_style(self, window):
        assert window.plot_style == {
            "original_data": {"visible": True, "color": "#120601", "linewidth": 1.3, "linestyle": "-", "marker": "None"},
            "total_fit": {"visible": True, "color": "#D62728", "linewidth": 2.2, "linestyle": "-"},
            "peaks": {"visible": True, "color": "#1F77B4", "linewidth": 1.4, "linestyle": "--"},
            "baseline": {"visible": True, "color": "#E67E22", "linewidth": 1.3, "linestyle": ":"},
            "residual": {"visible": True, "color": "#777777", "linewidth": 1.0, "linestyle": ":"},
            "title": {"text": "ROI Deconvolution Preview", "size": 12, "bold": True, "color": "#120601"},
            "x_label": {"text": X_LABEL, "size": 10, "bold": False},
            "y_label": {"text": Y_LABEL, "size": 10, "bold": False},
            "ticks": {"size": 9, "bold": False},
            "frame": {"linewidth": 1.0},
        }

    def test_the_figure_is_white_with_tight_layout(self, window):
        assert to_hex(window.figure.get_facecolor()) == "#ffffff" and to_hex(window.axes.get_facecolor()) == "#ffffff"
        assert type(window.figure.get_layout_engine()).__name__ == "TightLayoutEngine"


class TestLayout:
    def test_the_plot_and_controls_sit_side_by_side(self, window):
        splitter = window.centralWidget().findChild(QSplitter)

        assert splitter.orientation() == Qt.Orientation.Horizontal and splitter.count() == 2 and splitter.widget(1) is window.controls_scroll_area

    def test_the_controls_scroll_vertically_only(self, window):
        area = window.controls_scroll_area

        assert area.widgetResizable() and area.widget() is window.controls_panel and area.frameShape() == QFrame.Shape.NoFrame
        assert area.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff and area.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded

    def test_the_controls_panel_has_a_minimum_width(self, window):
        assert window.controls_panel.minimumWidth() == 320

    def test_the_results_area_is_a_limited_scroll_area(self, window):
        area = window.results_scroll_area

        assert area.widgetResizable() and area.widget() is window.results_panel and area.minimumHeight() == 185 and area.maximumHeight() == 280
        assert area.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded and area.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded
        assert area.frameShape() == QFrame.Shape.NoFrame

    def test_the_roi_is_described(self, window):
        texts = [label.text() for label in window.controls_panel.findChildren(QLabel)]

        assert ROI_TEXT in texts and "11 data points" in texts


class TestSettings:
    def test_the_mode_choices(self, window):
        assert items(window.mode_combo) == ["Auto Select 1\u20135 Peaks", "Manual Peak Count"] and window.mode_combo.currentIndex() == 0

    def test_the_model_choices(self, window):
        assert items(window.model_combo) == ["Lorentzian", "Gaussian", "Pseudo-Voigt"] and window.model_combo.currentText() == "Lorentzian"

    def test_the_baseline_choices(self, window):
        assert items(window.baseline_combo) == ["None", "Constant", "Linear"] and window.baseline_combo.currentText() == "Constant"

    def test_the_direction_choices(self, window):
        assert items(window.direction_combo) == list(PEAK_DIRECTIONS) and window.direction_combo.currentText() == DEFAULT_PEAK_DIRECTION
        assert "Positive only" in window.direction_combo.toolTip() and "Negative only" in window.direction_combo.toolTip()

    def test_the_peak_count_is_a_whole_number_between_one_and_five(self, window):
        spin = window.peak_count_spin

        assert (spin.minimum(), spin.maximum(), spin.decimals(), spin.value()) == (1.0, 5.0, 0, 2.0) and not spin.isEnabled()

    def test_the_mode_change_reaches_the_mode_handler(self, qtbot, monkeypatch):
        received = []
        monkeypatch.setattr(OneDDeconvolutionWindow, "_update_mode_controls", lambda self, *args: received.append(args))
        window = build(qtbot)

        window.mode_combo.setCurrentText("Manual Peak Count")

        assert received[-1] == ("Manual Peak Count",)


class TestActions:
    def test_the_buttons_and_their_roles(self, window):
        assert [button.text() for button in (window.run_button, window.accept_button, window.clear_button, window.close_button)] == [
            "Run Deconvolution", "Accept Fit in Main Plotter", "Clear Deconvolution", "Close",
        ]
        assert window.run_button.property("primary") is True and window.accept_button.property("primary") is True and window.clear_button.property("danger") is True

    def test_only_running_is_possible_at_first(self, window):
        assert window.run_button.isEnabled() and window.close_button.isEnabled() and not window.accept_button.isEnabled() and not window.clear_button.isEnabled()

    def test_the_buttons_reach_their_handlers(self, qtbot, monkeypatch):
        received = []

        for name in ("run_deconvolution", "accept_current_fit", "clear_deconvolution"):
            monkeypatch.setattr(OneDDeconvolutionWindow, name, lambda self, *args, _n=name: received.append(_n))

        window = build(qtbot)
        window.accept_button.setEnabled(True)
        window.clear_button.setEnabled(True)

        window.run_button.click()
        window.accept_button.click()
        window.clear_button.click()

        assert received == ["run_deconvolution", "accept_current_fit", "clear_deconvolution"]

    def test_the_close_button_closes_the_window(self, window, qtbot):
        window.show()

        window.close_button.click()

        assert not window.isVisible()

    def test_the_status_hint(self, window):
        assert window.status_label.text() == "Choose automatic or manual mode, then run deconvolution." and window.status_label.wordWrap()
        assert window.status_label.styleSheet() == "color: #9CA3AF;"


class TestTitleControls:
    def test_the_title_defaults(self, window):
        assert window.title_text_edit.text() == "ROI Deconvolution Preview" and window.title_text_edit.maximumHeight() == 48
        assert (window.title_size_spin.minimum(), window.title_size_spin.maximum(), window.title_size_spin.value()) == (6, 48, 12)
        assert window.title_bold_check.isChecked()

    def test_the_title_colour_button_shows_the_colour(self, window):
        assert window.title_color_button.text() == "Choose Title Color" and window.title_color_button.styleSheet() == "background-color: #120601;"

    def test_the_title_colour_button_opens_the_colour_chooser(self, window, monkeypatch):
        calls = []
        monkeypatch.setattr(window, "_choose_color", lambda *args: calls.append(args))

        window.title_color_button.click()

        assert calls == [("title", window.title_color_button)]


class TestLegendControls:
    def test_the_legend_defaults(self, window):
        assert window.legend_visible_check.isChecked() and not window.legend_bold_check.isChecked()
        assert items(window.legend_position_combo) == [
            "Best", "Upper right", "Upper left", "Lower right", "Lower left", "Center right", "Center left", "Upper center", "Lower center",
        ]
        assert (window.legend_font_size_spin.minimum(), window.legend_font_size_spin.maximum(), window.legend_font_size_spin.value()) == (6, 24, 9)


class TestAxisControls:
    def test_the_label_choices_start_with_the_given_label(self, window):
        x_items, y_items = items(window.x_label_edit), items(window.y_label_edit)

        assert window.x_label_edit.isEditable() and window.y_label_edit.isEditable()
        assert x_items[0] == X_LABEL and y_items[0] == Y_LABEL and x_items.count(X_LABEL) == 1 and y_items.count(Y_LABEL) == 1
        assert len(x_items) == 1 + len([text for text in X_AXIS_LABEL_PRESETS if text != X_LABEL])
        assert len(y_items) == 1 + len([text for text in Y_AXIS_LABEL_PRESETS if text != Y_LABEL])
        assert window.x_label_edit.currentText() == X_LABEL and window.y_label_edit.currentText() == Y_LABEL

    def test_a_label_that_is_also_a_preset_is_listed_once(self, qtbot):
        label = next(iter(X_AXIS_LABEL_PRESETS))

        window = build(qtbot, x_label=label)

        assert items(window.x_label_edit).count(label) == 1

    def test_the_text_size_controls(self, window):
        assert (window.axis_label_size_spin.minimum(), window.axis_label_size_spin.maximum(), window.axis_label_size_spin.value()) == (6, 36, 10)
        assert (window.tick_size_spin.minimum(), window.tick_size_spin.maximum(), window.tick_size_spin.value()) == (6, 30, 9)
        assert not window.axis_label_bold_check.isChecked() and not window.tick_bold_check.isChecked()
        assert window.axis_label_bold_check.text() == "Bold axis labels" and window.tick_bold_check.text() == "Bold axis numbers"

    def test_the_frame_thickness(self, window):
        spin = window.frame_width_spin

        assert (spin.minimum(), spin.maximum(), spin.singleStep(), spin.value(), spin.suffix()) == (0.0, 8.0, 0.1, 1.0, " pt")

    def test_the_appearance_group(self, window):
        assert window.appearance_group.title() == "Plot Appearance & Export"
