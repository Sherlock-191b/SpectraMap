# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The heat-map control panel: every section reads its settings and writes them back."""

import pytest
from PySide6.QtGui import QColor, QIcon
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QLineEdit, QPushButton, QSpinBox

from spectramap.core.constants import DPI_OPTIONS, MAPPED_PROPERTIES
from spectramap.gui import heatmap_controls as module
from spectramap.gui.heatmap_controls import HeatmapControls, create_colormap_preview_icon
from spectramap.visualization.colormap_manager import search_colormaps
from spectramap.visualization.plot_settings import default_plot_settings

pytestmark = pytest.mark.gui


@pytest.fixture(autouse=True)
def application(qapp):
    return qapp


@pytest.fixture(autouse=True)
def application(qapp):
    return qapp


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))

    return received


class FakeColorDialog:
    result = QColor()
    calls = []

    @staticmethod
    def getColor(initial, parent, title):
        FakeColorDialog.calls.append((initial.name(), parent, title))

        return FakeColorDialog.result


@pytest.fixture
def pick_color(monkeypatch):
    FakeColorDialog.calls = []
    monkeypatch.setattr(module, "QColorDialog", FakeColorDialog)

    def choose(name):
        FakeColorDialog.result = QColor(name) if name else QColor()

    return choose


@pytest.fixture
def controls(qtbot):
    widget = HeatmapControls()
    qtbot.addWidget(widget)

    return widget


@pytest.fixture
def emitted(controls):
    return record(controls.plot_settings_changed)


def drive(widget, value):
    if isinstance(widget, QCheckBox):
        widget.setChecked(value)
    elif isinstance(widget, QComboBox):
        widget.setCurrentText(value)
    elif isinstance(widget, QLineEdit):
        widget.setText(value)
        widget.editingFinished.emit()
    elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        widget.setValue(value)
    else:
        raise TypeError(widget)


class TestPreviewIcon:
    def test_a_colour_strip_icon_is_made_and_cached(self):
        icon = create_colormap_preview_icon("viridis", 40, 6)

        assert isinstance(icon, QIcon) and not icon.isNull()
        assert create_colormap_preview_icon("viridis", 40, 6) is icon
        assert create_colormap_preview_icon("viridis", 41, 6) is not icon


class TestInitialState:
    def test_the_given_settings_object_is_used(self, qtbot):
        settings = default_plot_settings()

        widget = HeatmapControls(settings)
        qtbot.addWidget(widget)

        assert widget.settings is settings and widget.collect_plot_settings() is settings

    def test_map_property_and_peak_choices(self, controls):
        combo = controls.property_combo

        assert [combo.itemText(i) for i in range(combo.count())] == list(MAPPED_PROPERTIES)
        assert combo.currentText() == controls.settings.quantity
        assert controls.selected_peak_combo.count() == 1 and controls.selected_peak_combo.itemText(0) == "Peak 1"

    @pytest.mark.parametrize("index", [-1, 0, 7])
    def test_an_out_of_range_peak_index_is_clamped_in_the_combo(self, qtbot, index):
        settings = default_plot_settings()
        settings.selected_peak_index = index

        widget = HeatmapControls(settings)
        qtbot.addWidget(widget)

        assert widget.selected_peak_combo.currentIndex() == 0

    def test_spatial_modes(self, controls):
        combo = controls.spatial_combo

        assert [combo.itemData(i) for i in range(combo.count())] == ["micron_axes", "scale_bar"]
        assert combo.currentData() == controls.settings.spatial_mode

    def test_palette_choices_start_with_the_builtin_palette(self, controls):
        names = search_colormaps("")
        combo = controls.palette_combo

        assert [combo.itemData(i) for i in range(combo.count())] == list(names)
        assert combo.currentData() == controls.settings.color.palette_name
        assert not controls.builtin_palette_widget.isHidden() and controls.custom_palette_widget.isHidden()
        assert controls.reverse_check.isChecked() is controls.settings.color.reverse

    def test_custom_colour_buttons_show_the_stored_colours(self, controls):
        colors = controls.settings.color.custom_colors

        assert [b.text() for b in controls.custom_color_buttons] == colors[:3]
        assert [b.property("color_value") for b in controls.custom_color_buttons] == colors[:3]
        assert controls.custom_color_count.currentData() == 3
        assert controls.middle_color_position.value() == controls.settings.color.middle_color_position

    def test_a_custom_palette_with_two_colours_shows_the_custom_section(self, qtbot):
        settings = default_plot_settings()
        settings.color.palette_source = "custom"
        settings.color.custom_colors = ["#111111", "#222222"]

        widget = HeatmapControls(settings)
        qtbot.addWidget(widget)

        assert widget.palette_source_combo.currentData() == "custom"
        assert widget.builtin_palette_widget.isHidden() and not widget.custom_palette_widget.isHidden()
        assert widget.custom_color_count.currentData() == 2
        assert [b.text() for b in widget.custom_color_buttons] == ["#111111", "#222222", "#FFFFFF"]

    def test_the_remaining_sections_show_their_settings(self, controls):
        s = controls.settings

        assert controls.no_peak_button.text() == s.color.no_peak_color
        assert controls.colorbar_check.isChecked() is s.colorbar.visible
        assert controls.colorbar_position.currentText() == s.colorbar.position
        assert controls.colorbar_tick_count.value() == s.colorbar.major_tick_count
        assert controls.annotation_check.isChecked() is s.annotation.visible
        assert controls.title_edit.text() == s.text.title_text and controls.title_size.value() == s.text.title_size
        assert controls.frame_check.isChecked() is s.frame.visible and controls.frame_style.currentText() == s.frame.style
        assert controls.scalebar_check.isChecked() is s.scalebar.visible
        assert controls.scalebar_position.currentText() == s.scalebar.position
        assert controls.scalebar_label_edit.text() == s.scalebar.label

    def test_the_automatic_scale_bar_label_cannot_be_edited(self, controls):
        assert controls.scalebar_auto_label.isChecked() and not controls.scalebar_label_edit.isEnabled()

    def test_export_choices(self, controls):
        combo = controls.dpi_combo

        assert [combo.itemText(i) for i in range(combo.count())] == [str(v) for v in DPI_OPTIONS]
        assert combo.currentText() == "300"

    def test_nothing_is_announced_while_the_panel_is_built_or_blocked(self, controls):
        received = record(controls.plot_settings_changed)

        controls._building = True
        controls._emit_settings()

        assert received == []

        controls._building = False
        controls._emit_settings()

        assert received == [(controls.settings,)]


class TestMapProperty:
    @pytest.mark.parametrize("name, title", [
        ("peak_position", "Peak Position"),
        ("peak_amplitude", "Peak Amplitude"),
        ("peak_intensity", "Peak Intensity"),
        ("fwhm", "FWHM"),
        ("peak_area", "Peak Area"),
        ("fit_residual", "Fit Residual"),
        ("r_squared", "R\u00b2"),
        ("some_other_value", "Some Other Value"),
    ])
    def test_the_automatic_title_names_the_property(self, controls, name, title):
        assert controls._property_display_title(name) == title

    def test_choosing_a_property_updates_the_settings_and_the_title_once(self, controls, emitted):
        changed = record(controls.property_changed)

        controls.property_combo.setCurrentText("fwhm")

        assert controls.settings.quantity == "fwhm" and controls.settings.text.title_text == "FWHM"
        assert controls.title_edit.text() == "FWHM" and changed == [("fwhm",)]
        assert len(emitted) == 1 and emitted[0][0] is controls.settings

    def test_available_peaks_are_listed_with_their_labels(self, controls, emitted):
        selected = record(controls.selected_peak_changed)

        controls.set_available_peaks(3, ["A", "B"])

        combo = controls.selected_peak_combo
        assert [combo.itemText(i) for i in range(combo.count())] == ["A", "B", "Peak 3"]
        assert [combo.itemData(i) for i in range(combo.count())] == [0, 1, 2]
        assert selected == [(0,)] and len(emitted) == 1

    def test_at_least_one_peak_is_always_offered(self, controls):
        controls.set_available_peaks(0)

        assert controls.selected_peak_combo.count() == 1

    def test_shrinking_the_list_moves_the_selection_to_the_last_peak(self, controls):
        controls.set_available_peaks(3)
        controls.selected_peak_combo.setCurrentIndex(2)
        selected = record(controls.selected_peak_changed)

        controls.set_available_peaks(2)

        assert controls.selected_peak_combo.currentIndex() == 1 and controls.settings.selected_peak_index == 1
        assert selected == [(1,)]

    def test_choosing_a_peak_announces_it(self, controls, emitted):
        controls.set_available_peaks(3)
        selected = record(controls.selected_peak_changed)
        emitted.clear()

        controls.selected_peak_combo.setCurrentIndex(1)

        assert controls.settings.selected_peak_index == 1 and selected == [(1,)] and len(emitted) == 1


class TestSpatialAndOrientation:
    def test_the_spatial_mode_is_stored(self, controls, emitted):
        controls.spatial_combo.setCurrentIndex(1)

        assert controls.settings.spatial_mode == "scale_bar" and len(emitted) == 1

    @pytest.mark.parametrize("button, signal", [
        ("reset_view_button", "reset_view_requested"),
        ("rotate_button", "rotate_requested"),
        ("flip_horizontal_button", "flip_horizontal_requested"),
        ("flip_vertical_button", "flip_vertical_requested"),
        ("reset_orientation_button", "reset_orientation_requested"),
        ("save_button", "save_image_requested"),
        ("csv_button", "export_csv_requested"),
    ])
    def test_the_buttons_request_their_actions(self, controls, button, signal):
        received = record(getattr(controls, signal))

        getattr(controls, button).click()

        assert received == [()]

    def test_the_orientation_buttons_explain_themselves(self, controls):
        for name in ("rotate_button", "flip_horizontal_button", "flip_vertical_button", "reset_orientation_button"):
            assert getattr(controls, name).toolTip()


class TestColors:
    def test_switching_the_palette_source_swaps_the_sections(self, controls, emitted):
        controls.palette_source_combo.setCurrentIndex(1)

        assert controls.settings.color.palette_source == "custom"
        assert controls.builtin_palette_widget.isHidden() and not controls.custom_palette_widget.isHidden()

        controls.palette_source_combo.setCurrentIndex(0)

        assert controls.settings.color.palette_source == "builtin" and not controls.builtin_palette_widget.isHidden()
        assert len(emitted) == 2

    def test_a_builtin_palette_can_be_chosen_and_reversed(self, controls, emitted):
        names = search_colormaps("")
        other = next(name for name in names if name != controls.settings.color.palette_name)

        controls.palette_combo.setCurrentIndex(controls.palette_combo.findData(other))
        controls.reverse_check.setChecked(True)

        assert controls.settings.color.palette_name == other and controls.settings.color.reverse is True
        assert len(emitted) == 2

    def test_fewer_custom_colours_shorten_the_palette_and_select_it(self, controls, emitted):
        before = list(controls.settings.color.custom_colors)

        controls.custom_color_count.setCurrentIndex(0)

        assert controls.settings.color.custom_colors == before[:2]
        assert controls.settings.color.palette_source == "custom" and controls.palette_source_combo.currentData() == "custom"
        assert len(emitted) == 1

    def test_the_middle_colour_position_selects_the_custom_palette(self, controls):
        controls.middle_color_position.setValue(0.3)

        assert controls.settings.color.middle_color_position == pytest.approx(0.3)
        assert controls.settings.color.palette_source == "custom"

    def test_choosing_a_custom_colour(self, controls, emitted, pick_color):
        before = list(controls.settings.color.custom_colors)
        pick_color("#112233")

        controls.custom_color_buttons[1].click()

        assert controls.settings.color.custom_colors == [before[0], "#112233", before[2]]
        assert controls.custom_color_buttons[1].text() == "#112233"
        assert "#112233" in controls.custom_color_buttons[1].styleSheet()
        assert controls.settings.color.palette_source == "custom" and len(emitted) == 1
        assert FakeColorDialog.calls[0][0] == QColor(before[1]).name() and FakeColorDialog.calls[0][1] is controls

    def test_cancelling_the_colour_dialog_changes_nothing(self, controls, emitted, pick_color):
        before = controls.custom_color_buttons[0].text()
        pick_color(None)

        controls.custom_color_buttons[0].click()

        assert controls.custom_color_buttons[0].text() == before and emitted == []

    def test_an_unknown_button_index_is_ignored(self, controls, emitted, pick_color):
        controls.choose_custom_color(9)

        assert FakeColorDialog.calls == [] and emitted == []

    def test_the_no_peak_colour_can_be_changed(self, controls, emitted, pick_color):
        pick_color("#abcdef")

        controls.no_peak_button.click()

        assert controls.settings.color.no_peak_color == "#abcdef" and controls.no_peak_button.text() == "#abcdef"
        assert len(emitted) == 1

    def test_cancelling_the_no_peak_dialog_changes_nothing(self, controls, emitted, pick_color):
        before = controls.settings.color.no_peak_color
        pick_color(None)

        controls.no_peak_button.click()

        assert controls.settings.color.no_peak_color == before and emitted == []

    def test_a_colour_button_shows_its_colour(self, controls):
        controls._set_color_button(controls.no_peak_button, "#0a0b0c")

        assert controls.no_peak_button.text() == "#0a0b0c" and controls.no_peak_button.property("color_value") == "#0a0b0c"
        assert "background-color: #0a0b0c" in controls.no_peak_button.styleSheet()


COLORBAR_CHANGES = [
    ("colorbar_check", False, "visible", False),
    ("colorbar_position", "bottom", "position", "bottom"),
    ("colorbar_heading", "Counts", "heading", "Counts"),
    ("colorbar_heading_size", 14, "heading_size", 14),
    ("colorbar_heading_weight", "bold", "heading_weight", "bold"),
    ("colorbar_tick_count", 7, "major_tick_count", 7),
    ("colorbar_tick_size", 12, "tick_label_size", 12),
    ("colorbar_tick_weight", "bold", "tick_label_weight", "bold"),
    ("colorbar_tick_side", "both", "tick_label_side", "both"),
    ("colorbar_gap", 20.5, "distance_from_map", 20.5),
]

TEXT_CHANGES = [
    ("title_visible", False, "title_visible", False),
    ("title_edit", "My title", "title_text", "My title"),
    ("title_size", 20, "title_size", 20),
    ("title_weight", "bold", "title_weight", "bold"),
    ("title_alignment", "right", "title_alignment", "right"),
]

FRAME_CHANGES = [
    ("frame_check", False, "visible", False),
    ("frame_width", 2.5, "width", 2.5),
    ("frame_style", "dashed", "style", "dashed"),
    ("frame_opacity", 0.5, "opacity", 0.5),
]

SCALEBAR_CHANGES = [
    ("scalebar_check", True, "visible", True),
    ("scalebar_position", "outside top", "position", "outside top"),
    ("scalebar_width", 4.0, "width", 4.0),
    ("scalebar_label_check", False, "label_visible", False),
    ("scalebar_label_size", 14, "label_size", 14),
    ("scalebar_label_weight", "bold", "label_weight", "bold"),
    ("scalebar_label_position", "left", "label_position", "left"),
]


class TestSectionsWriteTheirSettings:
    @pytest.mark.parametrize("widget, value, attribute, expected", COLORBAR_CHANGES)
    def test_colour_bar(self, controls, emitted, widget, value, attribute, expected):
        drive(getattr(controls, widget), value)

        assert getattr(controls.settings.colorbar, attribute) == expected and len(emitted) >= 1

    @pytest.mark.parametrize("widget, value, attribute, expected", TEXT_CHANGES)
    def test_title(self, controls, emitted, widget, value, attribute, expected):
        drive(getattr(controls, widget), value)

        assert getattr(controls.settings.text, attribute) == expected and len(emitted) >= 1

    @pytest.mark.parametrize("widget, value, attribute, expected", FRAME_CHANGES)
    def test_frame(self, controls, emitted, widget, value, attribute, expected):
        drive(getattr(controls, widget), value)

        assert getattr(controls.settings.frame, attribute) == expected and len(emitted) >= 1

    @pytest.mark.parametrize("widget, value, attribute, expected", SCALEBAR_CHANGES)
    def test_scale_bar(self, controls, emitted, widget, value, attribute, expected):
        drive(getattr(controls, widget), value)

        assert getattr(controls.settings.scalebar, attribute) == expected and len(emitted) >= 1

    @pytest.mark.parametrize("button, section, attribute", [
        ("title_color_button", "text", "title_color"),
        ("frame_color_button", "frame", "color"),
        ("scalebar_color_button", "scalebar", "color"),
        ("scalebar_label_color_button", "scalebar", "label_color"),
    ])
    def test_colour_buttons_store_the_chosen_colour(self, controls, emitted, pick_color, button, section, attribute):
        pick_color("#00ff00")

        getattr(controls, button).click()

        assert getattr(getattr(controls.settings, section), attribute) == "#00ff00"
        assert getattr(controls, button).text() == "#00ff00" and len(emitted) == 1

    @pytest.mark.parametrize("button, section, attribute", [
        ("title_color_button", "text", "title_color"),
        ("frame_color_button", "frame", "color"),
        ("scalebar_color_button", "scalebar", "color"),
        ("scalebar_label_color_button", "scalebar", "label_color"),
    ])
    def test_cancelling_a_colour_dialog_keeps_the_colour(self, controls, emitted, pick_color, button, section, attribute):
        before = getattr(getattr(controls.settings, section), attribute)
        pick_color(None)

        getattr(controls, button).click()

        assert getattr(getattr(controls.settings, section), attribute) == before and emitted == []


class TestAnnotations:
    @pytest.fixture
    def warning(self, monkeypatch):
        calls = []
        answer = {"value": True}

        def show(parent):
            calls.append(parent)

            return answer["value"]

        monkeypatch.setattr(module, "show_cell_value_warning", show)

        return SimpleCalls(calls, answer)

    def test_turning_the_values_on_asks_first_and_then_shows_them(self, controls, emitted, warning):
        controls.annotation_check.setChecked(True)

        assert warning.calls == [controls] and controls.settings.annotation.visible is True and len(emitted) == 1

    def test_declining_the_warning_leaves_the_values_off(self, controls, emitted, warning):
        warning.answer["value"] = False

        controls.annotation_check.setChecked(True)

        assert controls.annotation_check.isChecked() is False
        assert controls.settings.annotation.visible is False and emitted == []

    def test_no_warning_when_the_values_are_already_shown_or_stay_off(self, controls, warning):
        controls.annotation_check.setChecked(True)
        warning.calls.clear()

        controls.annotation_decimals.setValue(4)
        controls.annotation_check.setChecked(False)
        controls.annotation_decimals.setValue(5)

        assert warning.calls == [] and controls.settings.annotation.decimal_places == 5
        assert controls.settings.annotation.visible is False


class SimpleCalls:
    def __init__(self, calls, answer):
        self.calls = calls
        self.answer = answer


class TestScaleBarLabel:
    def test_the_length_updates_the_automatic_label(self, controls, emitted):
        controls.scalebar_length.setValue(10.0)

        unit = controls.settings.scalebar.unit
        assert controls.scalebar_label_edit.text() == f"10 {unit}" and controls.settings.scalebar.label == f"10 {unit}"
        assert controls.settings.scalebar.length == 10.0 and len(emitted) >= 1

    def test_a_manual_label_is_kept_when_the_length_changes(self, controls):
        controls.scalebar_auto_label.setChecked(False)
        controls.scalebar_label_edit.setText("Custom")

        controls.scalebar_length.setValue(12.0)

        assert controls.scalebar_label_edit.text() == "Custom" and controls.settings.scalebar.label == "Custom"
        assert controls.settings.scalebar.auto_label is False

    def test_the_label_can_be_edited_only_when_it_is_not_automatic(self, controls):
        controls.scalebar_auto_label.setChecked(False)

        assert controls.scalebar_label_edit.isEnabled()

        controls.scalebar_auto_label.setChecked(True)

        assert not controls.scalebar_label_edit.isEnabled()

    def test_switching_back_to_automatic_restores_the_computed_label(self, controls):
        controls.scalebar_auto_label.setChecked(False)
        controls.scalebar_label_edit.setText("Custom")

        controls.scalebar_auto_label.setChecked(True)

        unit = controls.settings.scalebar.unit
        assert controls.scalebar_label_edit.text() == f"{controls.scalebar_length.value():g} {unit}"
        assert controls.settings.scalebar.label == controls.scalebar_label_edit.text()


class TestCustomColourPadding:
    def test_choosing_a_colour_beyond_the_stored_list_pads_it_with_white(self, controls, emitted, pick_color):
        controls.settings.color.custom_colors = ["#111111"]
        pick_color("#112233")

        controls.custom_color_buttons[2].click()

        shown = [button.text() for button in controls.custom_color_buttons[:3]]
        assert controls.settings.color.custom_colors == [shown[0], shown[1], "#112233"]
        assert shown[2] == "#112233" and len(emitted) == 1
