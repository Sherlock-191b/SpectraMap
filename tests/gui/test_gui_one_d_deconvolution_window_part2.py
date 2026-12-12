# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D deconvolution window, second part: curve controls, wiring, results panel, mode controls and seeding controls."""

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractSpinBox, QCheckBox, QComboBox, QGroupBox, QHeaderView, QLabel, QLineEdit, QPlainTextEdit, QTableWidget,
)

from spectramap.gui.fill_style import VIEW_COMPONENTS
from spectramap.gui.one_d_deconvolution_window import OneDDeconvolutionWindow

pytestmark = pytest.mark.gui

X_LABEL = "Raman shift (cm-1)"
Y_LABEL = "Intensity (a.u.)"

CURVES = {
    "original_data": ("Original Data", "#120601", 1.3, "-", True),
    "total_fit": ("Total Fit", "#D62728", 2.2, "-", False),
    "peaks": ("Individual Peaks (auto colors)", "#1F77B4", 1.4, "--", False),
    "baseline": ("Baseline", "#E67E22", 1.3, ":", False),
    "residual": ("Residual", "#777777", 1.0, ":", False),
}
LINE_INDEX = {"-": 0, "--": 1, ":": 2, "-.": 3}


def items(combo):
    return [combo.itemText(i) for i in range(combo.count())]


def data(combo):
    return [combo.itemData(i) for i in range(combo.count())]


def build(qtbot):
    window = OneDDeconvolutionWindow(np.linspace(100.0, 200.0, 11), np.linspace(0.0, 10.0, 11), X_LABEL, Y_LABEL, "ROI: 100 to 200")
    qtbot.addWidget(window)

    return window


@pytest.fixture
def window(qtbot):
    return build(qtbot)


def group(window, title):
    return next(item for item in window.findChildren(QGroupBox) if item.title() == title)


def change(widget):
    if isinstance(widget, QCheckBox):
        widget.setChecked(not widget.isChecked())
    elif isinstance(widget, QComboBox):
        widget.setCurrentIndex((widget.currentIndex() + 1) % widget.count())
    elif isinstance(widget, QLineEdit):
        widget.setText(widget.text() + "x")
    elif isinstance(widget, QAbstractSpinBox):
        widget.setValue(widget.minimum() if widget.value() != widget.minimum() else widget.maximum())
    else:
        raise TypeError(widget)


class TestCurveControls:
    def test_the_five_curves_have_their_own_groups(self, window):
        assert list(window.curve_controls) == list(CURVES)

        for key, (title, *_rest) in CURVES.items():
            assert group(window, title) is not None

    @pytest.mark.parametrize("key", list(CURVES))
    def test_each_curve_starts_from_its_style(self, window, key):
        _, color, width, line, _ = CURVES[key]
        controls = window.curve_controls[key]

        assert controls["visible"].isChecked() and controls["visible"].text() == "Show"
        assert controls["color"].text() == "Choose color" and controls["color"].styleSheet() == f"background-color: {color};"
        assert (controls["width"].minimum(), controls["width"].maximum(), controls["width"].singleStep(), controls["width"].value()) == (0.1, 10.0, 0.1, width)
        assert items(controls["line"]) == ["Solid", "Dashed", "Dotted", "Dash-dot"] and data(controls["line"]) == ["-", "--", ":", "-."]
        assert controls["line"].currentIndex() == LINE_INDEX[line]

    def test_only_the_original_data_has_a_marker_choice(self, window):
        assert [key for key, controls in window.curve_controls.items() if "marker" in controls] == ["original_data"]

        marker = window.curve_controls["original_data"]["marker"]

        assert items(marker) == ["Line only", "Points", "Line + points"] and data(marker) == ["None", "o", "o"] and marker.currentIndex() == 0

    @pytest.mark.parametrize("key", list(CURVES))
    def test_each_colour_button_opens_the_chooser_for_its_curve(self, window, monkeypatch, key):
        calls = []
        monkeypatch.setattr(window, "_choose_color", lambda *args: calls.append(args))
        button = window.curve_controls[key]["color"]

        button.click()

        assert calls == [(key, button)]

    def test_the_fill_controls_start_in_the_components_view(self, window):
        assert window.fill_controls.settings().view == VIEW_COMPONENTS


class TestWiring:
    @pytest.fixture
    def wired(self, qtbot, monkeypatch):
        received = []

        for name in ("_apply_plot_appearance", "_export_preview_image", "_export_fit_csv"):
            monkeypatch.setattr(OneDDeconvolutionWindow, name, lambda self, *args, _n=name: received.append(_n))

        window = build(qtbot)
        received.clear()
        window.received = received

        return window

    @pytest.mark.parametrize("name", [
        "title_size_spin", "title_bold_check", "axis_label_size_spin", "axis_label_bold_check", "tick_size_spin", "tick_bold_check",
        "frame_width_spin", "legend_visible_check", "legend_position_combo", "legend_font_size_spin", "legend_bold_check", "title_text_edit",
        "x_label_edit", "y_label_edit",
    ])
    def test_each_appearance_control_redraws_the_preview(self, wired, name):
        change(getattr(wired, name))

        assert "_apply_plot_appearance" in wired.received

    def test_every_curve_control_redraws_the_preview(self, wired):
        for key, controls in wired.curve_controls.items():
            for name in ("visible", "width", "line", "marker"):
                if name not in controls:
                    continue

                wired.received.clear()

                change(controls[name])

                assert "_apply_plot_appearance" in wired.received, (key, name)

    def test_the_colour_buttons_do_not_redraw_on_their_own(self, wired, monkeypatch):
        monkeypatch.setattr(wired, "_choose_color", lambda *args: None)

        for controls in wired.curve_controls.values():
            controls["color"].click()

        assert wired.received == []

    def test_the_fill_controls_redraw_the_preview(self, wired):
        wired.fill_controls.changed.emit()

        assert "_apply_plot_appearance" in wired.received

    def test_the_export_buttons_reach_their_handlers(self, wired):
        wired.export_image_button.click()
        wired.export_csv_button.click()

        assert wired.received == ["_export_preview_image", "_export_fit_csv"]


class TestExportControls:
    def test_the_export_group(self, window):
        spin = window.export_dpi_spin

        assert (spin.minimum(), spin.maximum(), spin.singleStep(), spin.value()) == (72, 1200, 50, 300)
        assert window.export_image_button.text() == "Export Preview Image..." and window.export_csv_button.text() == "Export Fit CSV..."
        assert window.export_image_button.property("primary") is True and window.export_csv_button.property("primary") is True

    def test_the_appearance_panel_holds_all_its_groups(self, window):
        titles = [item.title() for item in window.appearance_group.findChildren(QGroupBox)]

        for title in ("Title", "Legend", "Axis Labels and Numbers", "Curves", "Export"):
            assert title in titles


class TestResultsPanel:
    def test_the_three_result_groups(self, window):
        titles = [item.title() for item in window.results_panel.findChildren(QGroupBox)]

        assert titles == ["Peak Parameters", "Model Comparison", "Diagnostics"]

    def test_the_groups_share_the_width(self, window):
        layout = window.results_panel.layout()

        assert [layout.stretch(index) for index in range(3)] == [2, 1, 1] and window.results_panel.minimumWidth() == 900

    @pytest.mark.parametrize("name, text", [
        ("peak_results_label", "Run deconvolution to view peak parameters."), ("diagnostics_label", "Warnings and fit diagnostics appear here."),
    ])
    def test_the_text_boxes_start_with_a_hint(self, window, name, text):
        box = getattr(window, name)

        assert isinstance(box, QPlainTextEdit) and box.toPlainText() == text and box.isReadOnly() and not box.isUndoRedoEnabled()
        assert box.lineWrapMode() == QPlainTextEdit.LineWrapMode.WidgetWidth and box.minimumHeight() == 120

    def test_the_recommendation_box(self, window):
        box = window.recommendation_label

        assert box.toPlainText() == "" and box.isReadOnly() and not box.isUndoRedoEnabled() and box.maximumHeight() == 110
        assert box.lineWrapMode() == QPlainTextEdit.LineWrapMode.WidgetWidth

    def test_the_comparison_table_columns(self, window):
        table = window.comparison_table
        headers = [table.horizontalHeaderItem(index).text() for index in range(table.columnCount())]

        assert table.rowCount() == 0 and table.columnCount() == 15
        assert headers == [
            "Peaks", "Status", "R\u00b2", "Adj. R\u00b2", "RSS", "Norm. RSS", "Reduced \u03c7\u00b2", "AIC", "AICc", "BIC", "\u0394BIC", "F-test p", "Valid Peaks",
            "Warnings", "Unresolved pairs",
        ]

    def test_the_comparison_table_behaviour(self, window):
        table = window.comparison_table
        header = table.horizontalHeader()

        assert table.editTriggers() == QTableWidget.EditTrigger.NoEditTriggers and table.selectionMode() == QTableWidget.SelectionMode.ContiguousSelection
        assert table.selectionBehavior() == QTableWidget.SelectionBehavior.SelectItems and table.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert not table.wordWrap() and table.alternatingRowColors() and not table.verticalHeader().isVisible()
        assert (table.minimumHeight(), table.maximumHeight()) == (120, 165)
        assert header.sectionResizeMode(0) == QHeaderView.ResizeMode.Interactive and not header.stretchLastSection()
        assert table.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded and table.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded

    def test_the_table_uses_the_windows_key_handler(self, window):
        assert window.comparison_table.keyPressEvent == window._comparison_table_key_press


class TestModeControls:
    @pytest.fixture
    def moded(self, window, monkeypatch):
        window.seeding_refreshes = []
        monkeypatch.setattr(window, "_refresh_seeding_visibility", lambda: window.seeding_refreshes.append(True))

        return window

    def test_manual_mode_enables_the_peak_count(self, moded):
        moded._update_mode_controls("Manual Peak Count")

        assert moded.peak_count_spin.isEnabled() and moded.run_button.text() == "Run Manual Deconvolution" and moded.accept_button.text() == "Accept Result in Main Plotter"
        assert moded.status_label.text() == (
            "Choose the number of peaks, then run multistart deconvolution. Several automatic initializations are tested."
        )
        assert moded.seeding_refreshes == [True]

    def test_automatic_mode_disables_the_peak_count(self, moded):
        moded._update_mode_controls("Manual Peak Count")

        moded._update_mode_controls("Auto Select 1\u20135 Peaks")

        assert not moded.peak_count_spin.isEnabled() and moded.run_button.text() == "Run Automatic Comparison" and moded.accept_button.text() == "Accept Recommended Result"
        assert moded.status_label.text().startswith("Automatic mode fits one through five peaks, then adds peaks one at a time.")
        assert moded.status_label.text().endswith("Selection stops at the first count that fails.") and moded.seeding_refreshes == [True, True]

    def test_the_mode_combo_drives_the_controls(self, moded):
        moded.mode_combo.setCurrentText("Manual Peak Count")

        assert moded.peak_count_spin.isEnabled() and moded.run_button.text() == "Run Manual Deconvolution"

        moded.mode_combo.setCurrentIndex(0)

        assert not moded.peak_count_spin.isEnabled() and moded.run_button.text() == "Run Automatic Comparison"

    def test_any_other_text_counts_as_automatic(self, moded):
        moded._update_mode_controls("something else")

        assert not moded.peak_count_spin.isEnabled() and moded.run_button.text() == "Run Automatic Comparison"


class TestSeedingControls:
    def test_the_seeding_choice(self, window):
        assert items(window.seeding_combo) == ["Auto", "Manual"] and not window.seeding_combo.isEnabled()
        assert "Auto starts from automatic guesses" in window.seeding_combo.toolTip() and window._seed_table_syncing is False

    def test_the_seed_table(self, window):
        table = window.seed_table

        assert table.rowCount() == 0 and table.columnCount() == 4
        assert [table.horizontalHeaderItem(index).text() for index in range(4)] == ["Center", "Height", "FWHM", "Mixing"]
        assert (table.minimumHeight(), table.maximumHeight()) == (140, 190) and table.horizontalHeader().sectionResizeMode(0) == QHeaderView.ResizeMode.Stretch

    def test_the_seed_hint(self, window):
        texts = [label.text() for label in window.seed_widget.findChildren(QLabel)]

        assert any(text.startswith("Edit the starting values or click centers on the preview.") for text in texts)
        assert any("Blank height, FWHM or mixing values are estimated automatically." in text for text in texts)

    def test_the_seed_buttons(self, window):
        assert window.fill_seeds_button.text() == "Fill Automatically" and not window.fill_seeds_button.isCheckable()
        assert window.pick_centers_button.text() == "Pick Centers on Preview" and window.pick_centers_button.isCheckable() and not window.pick_centers_button.isChecked()
