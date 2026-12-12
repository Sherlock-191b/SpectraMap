# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The overlay window, first part: the colour button, controls, style handling, selection table and picker."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFormLayout, QMessageBox

from spectramap.core.constants import OVERLAY_MODE_LINE, OVERLAY_MODE_PIXELS
from spectramap.gui import overlay_window as module
from spectramap.gui.overlay_window import (
    COLUMN_COLOR, COLUMN_COLUMN, COLUMN_NAME, COLUMN_ROW, COLUMN_SHOW, ColorButton, OverlayWindow,
)
from spectramap.visualization.overlay_style import (
    LEGEND_LOCATIONS, LINE_STYLES, MARKER_STYLES, NORMALIZATIONS, NORMALIZED_Y_LABEL, PLOT_TYPES, TICK_DIRECTIONS,
    X_LABEL_PRESETS, Y_LABEL_PRESETS, OverlayStyle,
)

pytestmark = pytest.mark.gui

X_LABEL = "Raman shift"
Y_LABEL = "Intensity (a.u.)"


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))

    return received


def items(combo):
    return [combo.itemText(i) for i in range(combo.count())]


def entry(index, visible=True):
    return SimpleNamespace(visible=visible, color=f"#aabb{index:02x}", label=f"Pixel {index}", row=index, column=index + 1)


class FakeSelection:
    def __init__(self, entries=None, mode=OVERLAY_MODE_PIXELS, legend=False, large=False):
        self.entries = list(entries or [])
        self.mode = mode
        self.legend_visible_by_default = legend
        self.needs_large_selection_warning = large
        self.calls = []

    @property
    def count(self):
        return len(self.entries)

    def set_mode(self, mode):
        self.calls.append(("set_mode", mode))
        self.mode = mode
        self.entries.clear()

    def set_label(self, index, text):
        self.calls.append(("set_label", index, text))

        if text.strip():
            self.entries[index].label = text.strip()

    def set_color(self, index, color):
        self.calls.append(("set_color", index, color))
        self.entries[index].color = color

    def remove_indices(self, rows):
        self.calls.append(("remove_indices", set(rows)))
        self.entries = [item for index, item in enumerate(self.entries) if index not in rows]

    def clear(self):
        self.calls.append(("clear",))
        self.entries.clear()

    def index_of(self, row, column):
        for index, item in enumerate(self.entries):
            if (item.row, item.column) == (row, column):
                return index

        return None

    def toggle_pixel(self, row, column, x_position, y_position):
        self.calls.append(("toggle_pixel", row, column, x_position, y_position))
        self.entries.append(entry(row))

    def set_pixels(self, pixels):
        self.calls.append(("set_pixels", list(pixels)))
        self.entries = [entry(row) for row, _ in pixels]


class BasicAdapter:
    def physical_position(self, row, column):
        return row * 10.0, column * 10.0


class LineAdapter(BasicAdapter):
    def pixels_on_line(self, *args):
        return []


class FakeDialog(QObject):
    finished = Signal(int)
    instances = []

    def __init__(self, adapter, selection, on_add, parent, line_mode=False, on_line=None):
        super().__init__()
        self.adapter, self.selection, self.on_add, self.parent_window = adapter, selection, on_add, parent
        self.line_mode, self.on_line = line_mode, on_line
        self.shown, self.raised, self.activated = False, 0, 0
        FakeDialog.instances.append(self)

    def show(self):
        self.shown = True

    def close(self):
        self.closed = getattr(self, "closed", 0) + 1

    def raise_(self):
        self.raised += 1

    def activateWindow(self):
        self.activated += 1


@pytest.fixture
def make(qtbot, monkeypatch):
    refreshes = []
    monkeypatch.setattr(OverlayWindow, "refresh_plot", lambda self, *args: refreshes.append(args))
    FakeDialog.instances = []
    monkeypatch.setattr(module, "PixelPickerDialog", FakeDialog)

    def build(selection=None, adapter=None, **kwargs):
        selection = selection if selection is not None else FakeSelection([entry(0), entry(1)])
        window = OverlayWindow(selection, lambda *args: None, x_label=X_LABEL, y_label=Y_LABEL, picker_adapter=adapter, **kwargs)
        qtbot.addWidget(window)
        refreshes.clear()
        window.refreshes = refreshes

        return window

    return build


@pytest.fixture
def window(make):
    return make()


@pytest.fixture
def colour(monkeypatch):
    state = SimpleNamespace(result=QColor("#123456"), calls=[])

    def get_color(*args, **kwargs):
        state.calls.append(args)

        return state.result

    monkeypatch.setattr(module.QColorDialog, "getColor", staticmethod(get_color))

    return state


class TestColorButton:
    def test_it_shows_its_colour(self, qtbot):
        button = ColorButton("#336699")
        qtbot.addWidget(button)

        assert button.color == "#336699" and "background-color: #336699" in button.styleSheet() and "border: 1px solid #888" in button.styleSheet()
        assert button.minimumWidth() == 52 and button.maximumWidth() == 52

    def test_setting_the_colour_updates_the_swatch(self, qtbot):
        button = ColorButton("#336699")
        qtbot.addWidget(button)
        received = record(button.color_changed)

        button.set_color("#ff0000")

        assert button.color == "#ff0000" and "background-color: #ff0000" in button.styleSheet() and received == []

    def test_choosing_a_colour_changes_it_and_announces_it(self, qtbot, colour):
        button = ColorButton("#336699")
        qtbot.addWidget(button)
        received = record(button.color_changed)

        button.click()

        assert button.color == "#123456" and received == [("#123456",)]
        assert colour.calls[0][0].name() == "#336699" and colour.calls[0][1] is button and colour.calls[0][2] == "Choose color"

    def test_cancelling_the_chooser_keeps_the_colour(self, qtbot, colour):
        button = ColorButton("#336699")
        qtbot.addWidget(button)
        received = record(button.color_changed)
        colour.result = QColor()

        button.click()

        assert button.color == "#336699" and received == []


class TestControls:
    def test_the_window_title(self, window):
        assert window.windowTitle() == "Overlay Plot"

    def test_the_double_spin_helper(self):
        spin = OverlayWindow._double_spin(0.5, 9.0, 0.25, 3)

        assert (spin.minimum(), spin.maximum(), spin.singleStep(), spin.decimals()) == (0.5, 9.0, 0.25, 3)

    def test_the_mode_choices(self, window):
        assert items(window.mode_combo) == ["Single pixels", "Line across map"]
        assert [window.mode_combo.itemData(i) for i in range(2)] == [OVERLAY_MODE_PIXELS, OVERLAY_MODE_LINE]

    def test_the_table_layout(self, window):
        headers = [window.table.horizontalHeaderItem(i).text() for i in range(5)]

        assert window.table.columnCount() == 5 and headers == ["Show", "Color", "Name", "Row", "Column"]
        assert not window.table.verticalHeader().isVisible() and window.table.minimumHeight() == 170
        assert window.table.selectionBehavior() == window.table.SelectionBehavior.SelectRows

    def test_the_column_constants(self):
        assert (COLUMN_SHOW, COLUMN_COLOR, COLUMN_NAME, COLUMN_ROW, COLUMN_COLUMN) == (0, 1, 2, 3, 4)

    def test_the_button_labels(self, window):
        assert (window.remove_button.text(), window.clear_button.text(), window.reset_style_button.text()) == ("Remove Selected", "Clear All", "Reset Style")
        assert (window.export_image_button.text(), window.export_csv_button.text()) == ("Export Image", "Export CSV")

    def test_the_info_label_wraps(self, window):
        assert window.info_label.wordWrap()

    def test_the_export_controls(self, window):
        assert window.dpi_spin.value() == 300 and (window.dpi_spin.minimum(), window.dpi_spin.maximum()) == (72, 1200)
        for spin in (window.export_width_spin, window.export_height_spin):
            assert spin.specialValueText() == "as shown" and spin.value() == 0.0 and (spin.minimum(), spin.maximum()) == (0.0, 40.0)

    def test_the_choice_lists_come_from_the_style_module(self, window):
        assert items(window.plot_type_combo) == list(PLOT_TYPES) and items(window.line_style_combo) == list(LINE_STYLES)
        assert items(window.marker_combo) == list(MARKER_STYLES) and items(window.tick_direction_combo) == list(TICK_DIRECTIONS)
        assert items(window.legend_location_combo) == list(LEGEND_LOCATIONS) and items(window.normalization_combo) == list(NORMALIZATIONS)

    def test_the_spin_ranges(self, window):
        assert (window.width_spin.minimum(), window.width_spin.maximum(), window.width_spin.decimals()) == (0.2, 6.0, 2)
        assert (window.marker_size_spin.minimum(), window.marker_size_spin.maximum()) == (1.0, 20.0)
        assert (window.alpha_spin.minimum(), window.alpha_spin.maximum(), window.alpha_spin.suffix()) == (10, 100, " %")
        assert (window.fill_opacity_spin.minimum(), window.fill_opacity_spin.maximum(), window.fill_opacity_spin.suffix()) == (5, 100, " %")
        assert (window.title_size_spin.minimum(), window.title_size_spin.maximum()) == (6, 40)
        assert (window.label_size_spin.minimum(), window.label_size_spin.maximum(), window.tick_size_spin.maximum()) == (6, 30, 30)
        assert (window.legend_size_spin.minimum(), window.legend_size_spin.maximum()) == (6, 24)
        assert (window.offset_spin.minimum(), window.offset_spin.maximum(), window.offset_spin.decimals()) == (-100.0, 100.0, 2)
        assert (window.frame_width_spin.minimum(), window.frame_width_spin.maximum()) == (0.0, 5.0)

    def test_the_placeholders(self, window):
        assert window.title_edit.placeholderText() == "No title"
        assert all(edit.placeholderText() == "auto" for edit in (window.x_min_edit, window.x_max_edit, window.y_min_edit, window.y_max_edit))

    def test_the_axis_label_choices_start_with_the_given_labels(self, window):
        x_items, y_items = items(window.x_label_combo), items(window.y_label_combo)

        assert window.x_label_combo.isEditable() and window.y_label_combo.isEditable()
        assert x_items[0] == X_LABEL and y_items[0] == Y_LABEL and x_items.count(X_LABEL) == 1 and y_items.count(Y_LABEL) == 1
        assert len(x_items) == 1 + len([text for text in X_LABEL_PRESETS if text != X_LABEL])
        assert len(y_items) == 1 + len([text for text in Y_LABEL_PRESETS if text != Y_LABEL])
        assert window.x_label_combo.currentText() == X_LABEL and window.y_label_combo.currentText() == Y_LABEL

    def test_the_fonts_are_listed(self, window):
        assert window.font_combo.count() > 0

    def test_the_default_checks(self, window):
        assert window.show_y_check.isChecked() and window.legend_frame_check.isChecked() and not window.fill_check.isChecked()

    def test_the_legend_follows_the_selection_default(self, make):
        assert make(FakeSelection(legend=True)).legend_check.isChecked() and not make(FakeSelection(legend=False)).legend_check.isChecked()

    def test_the_range_option_needs_a_range_provider(self, make):
        without, with_provider = make(), make(range_provider=lambda: (1.0, 2.0))
        without.data_group.setChecked(True)
        with_provider.data_group.setChecked(True)

        without.axes_group.setChecked(True)
        with_provider.axes_group.setChecked(True)
        assert not without.data_range_combo.isEnabled() and without.data_range_combo.currentText() == "Entire data"
        assert with_provider.data_range_combo.isEnabled() and with_provider.data_range_combo.currentText() == "ROI"

    def test_the_fill_controls_need_a_fit_provider(self, make):
        without, with_provider = make(), make(fit_provider=lambda: None)
        without.show()
        with_provider.show()

        assert not without.fill_controls.isVisible() and with_provider.fill_controls.isVisible()

    def test_the_default_colours_are_shown_on_the_buttons(self, window):
        assert window.background_button.color == window._current_style().background_color
        assert window.frame_button.color == window._current_style().frame_color


class TestGroups:
    @pytest.mark.parametrize("name, title, expanded", [
        ("lines_group", "Lines", True), ("text_group", "Title and Labels", True), ("axes_group", "Axes and Grid", False),
        ("legend_group", "Legend", False), ("data_group", "Data", False), ("appearance_group", "Appearance", False),
    ])
    def test_the_groups_start_expanded_or_collapsed(self, window, name, title, expanded):
        window.show()
        group = getattr(window, name)
        body = group.layout().itemAt(0).widget()

        assert group.title() == title and group.isCheckable() and group.isChecked() is expanded and body.isVisible() is expanded

    def test_a_group_collapses_and_expands_with_its_checkbox(self, window):
        window.show()
        body = window.axes_group.layout().itemAt(0).widget()

        window.axes_group.setChecked(True)

        assert body.isVisible()

        window.axes_group.setChecked(False)

        assert not body.isVisible()

    def test_a_group_can_be_made_directly(self, window):
        group = window._make_group("Test", QFormLayout(), expanded=False)

        assert group.title() == "Test" and group.isCheckable() and not group.isChecked() and group.toolTip() == "Tick to expand, untick to collapse."


def bump_combo(widget):
    widget.setCurrentIndex((widget.currentIndex() + 1) % widget.count())


def bump_spin(widget):
    widget.setValue(widget.minimum() if widget.value() != widget.minimum() else widget.maximum())


def toggle(widget):
    widget.setChecked(not widget.isChecked())


class TestRedrawWiring:
    @pytest.mark.parametrize("name", [
        "plot_type_combo", "line_style_combo", "marker_combo", "legend_location_combo", "x_label_combo", "y_label_combo",
        "normalization_combo", "font_combo", "tick_direction_combo",
    ])
    def test_the_combos_redraw(self, window, name):
        bump_combo(getattr(window, name))

        assert len(window.refreshes) >= 1

    @pytest.mark.parametrize("name", [
        "width_spin", "marker_size_spin", "alpha_spin", "title_size_spin", "label_size_spin", "tick_size_spin", "legend_size_spin",
        "offset_spin", "frame_width_spin", "fill_opacity_spin",
    ])
    def test_the_spins_redraw(self, window, name):
        bump_spin(getattr(window, name))

        assert len(window.refreshes) >= 1

    @pytest.mark.parametrize("name", [
        "title_bold_check", "label_bold_check", "tick_bold_check", "grid_check", "invert_x_check", "show_y_check", "legend_check",
        "legend_frame_check", "fill_check",
    ])
    def test_the_checks_redraw(self, window, name):
        toggle(getattr(window, name))

        assert len(window.refreshes) >= 1

    def test_the_title_text_redraws(self, window):
        window.title_edit.setText("A title")

        assert len(window.refreshes) >= 1

    @pytest.mark.parametrize("name", ["x_min_edit", "x_max_edit", "y_min_edit", "y_max_edit"])
    def test_a_finished_limit_edit_redraws(self, window, name):
        getattr(window, name).editingFinished.emit()

        assert len(window.refreshes) == 1

    @pytest.mark.parametrize("name", ["background_button", "frame_button"])
    def test_a_chosen_colour_redraws(self, window, name):
        getattr(window, name).color_changed.emit("#00ff00")

        assert len(window.refreshes) == 1


class TestTitleColour:
    def test_the_button_shows_the_colour(self, window):
        window._title_color = "#336699"

        window._show_title_color()

        assert "background-color: #336699" in window.title_color_button.styleSheet() and "color: white" in window.title_color_button.styleSheet()

    def test_choosing_a_colour_updates_and_redraws(self, window, colour):
        window.title_color_button.click()

        assert window._title_color == "#123456" and "#123456" in window.title_color_button.styleSheet() and len(window.refreshes) == 1
        assert colour.calls[0][2] == "Choose title color"

    def test_cancelling_keeps_the_colour(self, window, colour):
        before = window._title_color
        colour.result = QColor()

        window.title_color_button.click()

        assert window._title_color == before and window.refreshes == []


class TestNormalisationLabel:
    def test_normalising_switches_the_default_y_label(self, window):
        window.normalization_combo.setCurrentText(list(NORMALIZATIONS)[1])

        assert window.y_label_combo.currentText() == NORMALIZED_Y_LABEL

    def test_switching_back_restores_the_y_label(self, window):
        window.normalization_combo.setCurrentText(list(NORMALIZATIONS)[1])

        window.normalization_combo.setCurrentText(NORMALIZATIONS[0])

        assert window.y_label_combo.currentText() == Y_LABEL

    def test_a_custom_y_label_is_kept(self, window):
        window.y_label_combo.setCurrentText("My own label")

        window.normalization_combo.setCurrentText(list(NORMALIZATIONS)[1])
        window.normalization_combo.setCurrentText(NORMALIZATIONS[0])

        assert window.y_label_combo.currentText() == "My own label"

    def test_nothing_changes_while_a_style_is_loading(self, window):
        window._loading_style = True

        window._on_normalization_changed(list(NORMALIZATIONS)[1])

        assert window.y_label_combo.currentText() == Y_LABEL


def customised(window):
    return replace(
        window.style, plot_type=list(PLOT_TYPES)[-1], line_style=list(LINE_STYLES)[-1], line_width=2.0, alpha=0.55, marker=list(MARKER_STYLES)[-1], marker_size=6.0,
        title="Hello", title_size=20, title_bold=True, title_color="#112233", x_label="Shift", y_label="Signal", label_size=15, label_bold=True,
        tick_size=13, tick_bold=True, tick_direction=list(TICK_DIRECTIONS)[-1], show_y_ticks=False, font_family=window.font_combo.itemText(window.font_combo.count() - 1),
        grid_visible=True, invert_x=True, x_min=1.5, x_max=None, y_min=None, y_max=1000.0, legend_visible=True, legend_location=list(LEGEND_LOCATIONS)[-1],
        legend_size=11, legend_frame=False, normalization=list(NORMALIZATIONS)[-1], offset=0.5, fill_under=True, fill_opacity=0.3, frame_color="#ff0000",
        frame_width=2.0, background_color="#00ff00",
    )


class TestStyle:
    def test_loading_a_style_shows_it_in_the_controls(self, window):
        window._load_style(customised(window))

        assert window.plot_type_combo.currentText() == list(PLOT_TYPES)[-1] and window.line_style_combo.currentText() == list(LINE_STYLES)[-1]
        assert window.width_spin.value() == 2.0 and window.alpha_spin.value() == 55 and window.marker_size_spin.value() == 6.0
        assert window.title_edit.text() == "Hello" and window.title_size_spin.value() == 20 and window.title_bold_check.isChecked()
        assert window._title_color == "#112233" and "#112233" in window.title_color_button.styleSheet()
        assert window.x_label_combo.currentText() == "Shift" and window.y_label_combo.currentText() == "Signal"
        assert (window.label_size_spin.value(), window.tick_size_spin.value()) == (15, 13) and window.label_bold_check.isChecked() and window.tick_bold_check.isChecked()
        assert window.grid_check.isChecked() and window.invert_x_check.isChecked() and not window.show_y_check.isChecked()
        assert (window.x_min_edit.text(), window.x_max_edit.text(), window.y_min_edit.text(), window.y_max_edit.text()) == ("1.5", "", "", "1000")
        assert window.legend_check.isChecked() and not window.legend_frame_check.isChecked() and window.legend_size_spin.value() == 11
        assert window.normalization_combo.currentText() == list(NORMALIZATIONS)[-1] and window.offset_spin.value() == 0.5
        assert window.fill_check.isChecked() and window.fill_opacity_spin.value() == 30
        assert (window.frame_button.color, window.frame_width_spin.value(), window.background_button.color) == ("#ff0000", 2.0, "#00ff00")
        assert window._style_ready is True and window._loading_style is False

    def test_loading_a_style_keeps_the_normalised_y_label_choice(self, window):
        window._load_style(customised(window))

        assert window.y_label_combo.currentText() == "Signal"

    def test_the_controls_round_trip_through_a_style(self, window):
        style = customised(window)

        window._load_style(style)

        assert window._current_style() == style

    def test_the_current_style_reads_the_controls(self, window):
        window.title_edit.setText("  Padded title  ")
        window.alpha_spin.setValue(40)
        window.fill_opacity_spin.setValue(60)
        window.x_min_edit.setText("2.5")
        window.x_max_edit.setText("")

        style = window._current_style()

        assert style.title == "Padded title" and style.alpha == 0.4 and style.fill_opacity == 0.6 and style.x_min == 2.5 and style.x_max is None

    def test_resetting_restores_the_defaults(self, window, monkeypatch):
        defaults = window._current_style()
        cleared = []
        monkeypatch.setattr(window.plot_toolbar, "clear_view", lambda: cleared.append(True))
        window._load_style(customised(window))
        window.refreshes.clear()

        window.reset_style_button.click()

        assert window._current_style() == defaults and cleared == [True] and len(window.refreshes) >= 1


class TestModeSwitch:
    @pytest.fixture
    def ask(self, monkeypatch):
        state = SimpleNamespace(answer=QMessageBox.StandardButton.Yes, calls=[])

        def question(*args, **kwargs):
            state.calls.append(args)

            return state.answer

        monkeypatch.setattr(module.QMessageBox, "question", staticmethod(question))

        return state

    def test_the_combo_follows_the_selection_mode(self, make):
        window = make(FakeSelection(mode=OVERLAY_MODE_LINE))

        assert window.mode_combo.currentData() == OVERLAY_MODE_LINE and window.selection.calls == []

    def test_switching_an_empty_selection_needs_no_question(self, make, ask):
        window = make(FakeSelection())
        received = record(window.selection_changed)

        window.mode_combo.setCurrentIndex(1)

        assert ask.calls == [] and window.selection.calls == [("set_mode", OVERLAY_MODE_LINE)] and received == [()]

    def test_switching_a_filled_selection_asks_first(self, window, ask):
        received = record(window.selection_changed)

        window.mode_combo.setCurrentIndex(1)

        assert ask.calls[0][1] == "Change selection mode" and "clears the current spectra list" in ask.calls[0][2]
        assert window.selection.calls == [("set_mode", OVERLAY_MODE_LINE)] and received == [()] and window.table.rowCount() == 0

    def test_declining_keeps_the_mode_and_the_combo(self, window, ask):
        ask.answer = QMessageBox.StandardButton.No
        received = record(window.selection_changed)

        window.mode_combo.setCurrentIndex(1)

        assert window.selection.calls == [] and window.mode_combo.currentData() == OVERLAY_MODE_PIXELS and received == [] and window.selection.count == 2

    def test_choosing_the_current_mode_changes_nothing(self, window, ask):
        window._on_mode_changed(0)

        assert ask.calls == [] and window.selection.calls == []

    def test_syncing_does_not_trigger_a_change(self, window, ask):
        window.selection.mode = OVERLAY_MODE_LINE

        window._sync_mode_combo()

        assert window.mode_combo.currentData() == OVERLAY_MODE_LINE and ask.calls == [] and window._loading_mode is False

    def test_a_change_during_loading_is_ignored(self, window, ask):
        window._loading_mode = True

        window._on_mode_changed(1)

        assert window.selection.calls == []


class TestReload:
    def test_the_info_text_counts_the_spectra(self, window):
        assert window.info_label.text() == "2 spectra selected."

    def test_a_large_selection_adds_a_warning(self, make):
        assert make(FakeSelection([entry(0)], large=True)).info_label.text() == "1 spectra selected. Large selection: plotting may be slow."

    def test_reloading_redraws_the_plot(self, window):
        window.reload()

        assert len(window.refreshes) == 1

    @pytest.mark.parametrize("adapter, mode, combo_enabled, add_enabled, text", [
        (None, OVERLAY_MODE_PIXELS, False, False, "Add Pixels from Map..."),
        (BasicAdapter(), OVERLAY_MODE_PIXELS, False, True, "Add Pixels from Map..."),
        (LineAdapter(), OVERLAY_MODE_PIXELS, True, True, "Add Pixels from Map..."),
        (LineAdapter(), OVERLAY_MODE_LINE, True, True, "Draw Line on Map..."),
        (BasicAdapter(), OVERLAY_MODE_LINE, False, False, "Draw Line on Map..."),
        (None, OVERLAY_MODE_LINE, False, False, "Draw Line on Map..."),
    ])
    def test_the_picker_controls_depend_on_the_adapter_and_mode(self, make, adapter, mode, combo_enabled, add_enabled, text):
        window = make(FakeSelection(mode=mode), adapter)

        assert window.mode_combo.isEnabled() is combo_enabled and window.add_button.isEnabled() is add_enabled and window.add_button.text() == text


class TestTable:
    def test_each_entry_becomes_a_row(self, window):
        table = window.table

        assert table.rowCount() == 2
        assert table.item(1, COLUMN_NAME).text() == "Pixel 1" and table.item(1, COLUMN_ROW).text() == "1" and table.item(1, COLUMN_COLUMN).text() == "2"
        assert table.item(1, COLUMN_COLOR).background().color().name() == "#aabb01"

    def test_the_visibility_check_follows_the_entry(self, make):
        window = make(FakeSelection([entry(0, visible=True), entry(1, visible=False)]))

        assert window.table.item(0, COLUMN_SHOW).checkState() == Qt.CheckState.Checked and window.table.item(1, COLUMN_SHOW).checkState() == Qt.CheckState.Unchecked

    def test_only_the_name_can_be_edited_and_only_visibility_checked(self, window):
        edit, check = Qt.ItemFlag.ItemIsEditable, Qt.ItemFlag.ItemIsUserCheckable

        assert window.table.item(0, COLUMN_NAME).flags() & edit and window.table.item(0, COLUMN_SHOW).flags() & check
        for column in (COLUMN_SHOW, COLUMN_COLOR, COLUMN_ROW, COLUMN_COLUMN):
            assert not window.table.item(0, column).flags() & edit
        for column in (COLUMN_COLOR, COLUMN_NAME, COLUMN_ROW, COLUMN_COLUMN):
            assert not window.table.item(0, column).flags() & check

    def test_repopulating_replaces_the_rows(self, window):
        window.selection.entries.append(entry(2))

        window._populate_table()

        assert window.table.rowCount() == 3 and window._loading is False and window.refreshes == []

    def test_unchecking_hides_the_spectrum_and_redraws(self, window):
        window.table.item(0, COLUMN_SHOW).setCheckState(Qt.CheckState.Unchecked)

        assert window.selection.entries[0].visible is False and len(window.refreshes) == 1

    def test_checking_shows_the_spectrum_again(self, make):
        window = make(FakeSelection([entry(0, visible=False)]))

        window.table.item(0, COLUMN_SHOW).setCheckState(Qt.CheckState.Checked)

        assert window.selection.entries[0].visible is True

    def test_renaming_a_spectrum(self, window):
        window.table.item(1, COLUMN_NAME).setText("  Sample A ")

        assert window.selection.calls == [("set_label", 1, "  Sample A ")] and window.selection.entries[1].label == "Sample A"
        assert window.table.item(1, COLUMN_NAME).text() == "Sample A" and len(window.refreshes) == 1 and window._loading is False

    def test_a_blank_name_restores_the_old_one(self, window):
        window.table.item(1, COLUMN_NAME).setText("   ")

        assert window.table.item(1, COLUMN_NAME).text() == "Pixel 1"

    def test_other_columns_do_not_redraw(self, window):
        window.table.item(0, COLUMN_ROW).setText("9")

        assert window.refreshes == [] and window.selection.calls == []

    def test_changes_while_loading_are_ignored(self, window):
        window._loading = True

        window.table.item(0, COLUMN_SHOW).setCheckState(Qt.CheckState.Unchecked)

        assert window.selection.entries[0].visible is True and window.refreshes == []

    def test_an_item_outside_the_selection_is_ignored(self, window):
        stray = SimpleNamespace(row=lambda: 7, column=lambda: COLUMN_SHOW, checkState=lambda: Qt.CheckState.Unchecked)

        window._on_item_changed(stray)

        assert window.refreshes == [] and all(item.visible for item in window.selection.entries)


class TestColourEditing:
    def test_double_clicking_a_colour_changes_it(self, window, colour):
        window._on_cell_double_clicked(1, COLUMN_COLOR)

        assert window.selection.calls == [("set_color", 1, "#123456")] and window.table.item(1, COLUMN_COLOR).background().color().name() == "#123456"
        assert len(window.refreshes) == 1 and colour.calls[0][0].name() == "#aabb01" and colour.calls[0][2] == "Choose spectrum color"

    def test_cancelling_changes_nothing(self, window, colour):
        colour.result = QColor()

        window._on_cell_double_clicked(1, COLUMN_COLOR)

        assert window.selection.calls == [] and window.refreshes == []

    @pytest.mark.parametrize("row, column", [(0, COLUMN_NAME), (0, COLUMN_SHOW), (5, COLUMN_COLOR), (-1, COLUMN_COLOR)])
    def test_other_cells_do_nothing(self, window, colour, row, column):
        window._on_cell_double_clicked(row, column)

        assert colour.calls == [] and window.selection.calls == []


class TestRemoval:
    def test_the_selected_rows_are_removed(self, window):
        received = record(window.selection_changed)
        window.table.selectRow(1)

        window.remove_button.click()

        assert window.selection.calls == [("remove_indices", {1})] and window.table.rowCount() == 1 and received == [()]

    def test_without_a_selection_nothing_is_removed(self, window):
        window.remove_button.click()

        assert window.selection.calls == []

    def test_clearing_empties_the_list(self, window):
        received = record(window.selection_changed)

        window.clear_button.click()

        assert window.selection.calls == [("clear",)] and window.table.rowCount() == 0 and window.info_label.text() == "0 spectra selected." and received == [()]


class TestPicker:
    def test_without_an_adapter_nothing_opens(self, window):
        window._open_picker()

        assert FakeDialog.instances == []

    def test_the_picker_opens_with_the_selection_callbacks(self, make):
        window = make(adapter=BasicAdapter())

        window.add_button.click()

        dialog = FakeDialog.instances[0]
        assert dialog.adapter is window.picker_adapter and dialog.selection is window.selection and dialog.parent_window is window
        assert dialog.on_add == window._add_pixel and dialog.on_line == window._set_line_pixels and dialog.line_mode is False and dialog.shown

    def test_the_picker_knows_about_line_mode(self, make):
        window = make(FakeSelection(mode=OVERLAY_MODE_LINE), LineAdapter())

        window._open_picker()

        assert FakeDialog.instances[0].line_mode is True

    def test_opening_twice_raises_the_same_picker(self, make):
        window = make(adapter=BasicAdapter())

        window._open_picker()
        window._open_picker()

        dialog = FakeDialog.instances[0]
        assert len(FakeDialog.instances) == 1 and dialog.raised == 1 and dialog.activated == 1

    def test_closing_the_picker_allows_a_new_one(self, make):
        window = make(adapter=BasicAdapter())
        window._open_picker()

        FakeDialog.instances[0].finished.emit(0)
        window._open_picker()

        assert window._picker is FakeDialog.instances[1] and len(FakeDialog.instances) == 2


class TestAddingPixels:
    def test_a_new_pixel_is_added_at_its_physical_position(self, make):
        window = make(FakeSelection(), BasicAdapter())
        received = record(window.selection_changed)

        assert window._add_pixel(3, 4) is True

        assert window.selection.calls == [("toggle_pixel", 3, 4, 30.0, 40.0)] and window.table.rowCount() == 1 and received == [()]

    def test_a_listed_pixel_is_not_added_again(self, make):
        window = make(FakeSelection([entry(0)]), BasicAdapter())
        received = record(window.selection_changed)

        assert window._add_pixel(0, 1) is False

        assert window.selection.calls == [] and received == []

    def test_pixels_cannot_be_added_in_line_mode(self, make):
        window = make(FakeSelection(mode=OVERLAY_MODE_LINE), BasicAdapter())

        assert window._add_pixel(3, 4) is False and window.selection.calls == []

    def test_a_drawn_line_replaces_the_list(self, make):
        window = make(FakeSelection([entry(0)], legend=True), LineAdapter())
        received = record(window.selection_changed)

        window._set_line_pixels([(1, 1), (2, 2), (3, 3)])

        assert window.selection.calls == [("set_pixels", [(1, 1), (2, 2), (3, 3)])] and window.table.rowCount() == 3
        assert window.legend_check.isChecked() and received == [()] and window.info_label.text() == "3 spectra selected."
