# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D control panel, last part: ROI synchronisation, dataset summary, peak results, axis labels and colours."""

from types import SimpleNamespace

import pytest
from PySide6.QtGui import QColor

from spectramap.gui import one_d_controls as module
from spectramap.gui.one_d_controls import OneDControls

pytestmark = pytest.mark.gui

DEFAULT_ROI_TEXT = "Import data, then drag the ROI boundaries on the plot or enter Start and End values."


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))

    return received


@pytest.fixture
def controls(qtbot):
    widget = OneDControls()
    qtbot.addWidget(widget)

    return widget


def dataset(**overrides):
    values = dict(
        dataset_name="sample.csv", point_count=1024, x_range=(100.0, 3200.5), y_range=(0.0, 15000.0), x_unit="cm-1",
        y_unit="counts", x_label="Raman shift (cm\u207b\u00b9)", y_label="Intensity (counts)",
    )
    values.update(overrides)

    return SimpleNamespace(**values)


def peak(x, y):
    return SimpleNamespace(x_position=x, y_position=y)


ACTION_BUTTONS = (
    "baseline_preview_button", "baseline_apply_button", "baseline_reset_button", "detect_peaks_button", "clear_peaks_button",
    "run_fit_button", "export_data_button", "export_figure_button",
)


class TestRoiControls:
    def test_an_active_roi_fills_the_spins_in_increasing_order(self, controls):
        received = record(controls.roi_bounds_changed)

        controls.set_roi_controls(dataset(x_range=(100.0, 200.0)), 150.0, 120.0)

        assert (controls.roi_start_spin.minimum(), controls.roi_start_spin.maximum()) == (100.0, 200.0)
        assert (controls.roi_end_spin.minimum(), controls.roi_end_spin.maximum()) == (100.0, 200.0)
        assert (controls.roi_start_spin.value(), controls.roi_end_spin.value()) == (120.0, 150.0)
        assert controls.roi_start_spin.isEnabled() and controls.roi_end_spin.isEnabled() and controls.roi_clear_button.isEnabled()
        assert controls.roi_info_label.text() == "Drag the vertical boundaries or edit Start and End to adjust the selected ROI."
        assert received == []

    def test_the_step_is_a_thousandth_of_the_span(self, controls):
        controls.set_roi_controls(dataset(x_range=(100.0, 200.0)), 120.0, 150.0)

        assert controls.roi_start_spin.singleStep() == pytest.approx(0.1) and controls.roi_end_spin.singleStep() == pytest.approx(0.1)

    def test_a_zero_span_uses_a_unit_step(self, controls):
        controls.set_roi_controls(dataset(x_range=(5.0, 5.0)), None, None)

        assert controls.roi_start_spin.singleStep() == 1.0

    @pytest.mark.parametrize("start, end", [(None, None), (120.0, None), (None, 150.0)])
    def test_without_a_full_roi_default_bounds_are_proposed(self, controls, start, end):
        controls.set_roi_controls(dataset(x_range=(100.0, 200.0)), start, end)

        assert (controls.roi_start_spin.value(), controls.roi_end_spin.value()) == (110.0, 190.0)
        assert controls.roi_start_spin.isEnabled() and not controls.roi_clear_button.isEnabled()
        assert controls.roi_info_label.text() == "Enter Start and End values to create an ROI, or drag ROI boundaries on the plot."

    def test_no_dataset_resets_and_disables_the_controls(self, controls):
        controls.set_roi_controls(dataset(x_range=(100.0, 200.0)), 120.0, 150.0)

        controls.set_roi_controls(None, None, None)

        for spin in (controls.roi_start_spin, controls.roi_end_spin):
            assert (spin.minimum(), spin.maximum(), spin.value()) == (0.0, 1.0, 0.0) and not spin.isEnabled()

        assert not controls.roi_clear_button.isEnabled() and controls.roi_info_label.text() == DEFAULT_ROI_TEXT

    def test_the_synchronised_values_can_be_edited_and_announced(self, controls):
        controls.set_roi_controls(dataset(x_range=(100.0, 200.0)), 120.0, 150.0)
        received = record(controls.roi_bounds_changed)

        controls.roi_start_spin.setValue(125.0)
        controls.roi_start_spin.editingFinished.emit()

        assert received == [(125.0, 150.0)]


class TestDatasetSummary:
    def test_a_dataset_is_summarised(self, controls):
        controls.set_dataset_summary(dataset())

        assert controls.filename_label.text() == "sample.csv" and controls.point_count_label.text() == "1024"
        assert controls.x_range_label.text() == "100 to 3200.5 cm-1" and controls.y_range_label.text() == "0 to 15000 counts"
        assert controls.status_label.text() == "X-Y data loaded successfully. Drag ROI boundaries directly on the plot."

    def test_missing_units_leave_no_trailing_space(self, controls):
        controls.set_dataset_summary(dataset(x_unit="", y_unit=None))

        assert controls.x_range_label.text() == "100 to 3200.5" and controls.y_range_label.text() == "0 to 15000"

    @pytest.mark.parametrize("name", ["", None])
    def test_an_unnamed_dataset_gets_a_placeholder(self, controls, name):
        controls.set_dataset_summary(dataset(dataset_name=name))

        assert controls.filename_label.text() == "Untitled dataset"

    def test_loading_enables_the_analysis_tools_except_clearing_the_fit(self, controls):
        controls.set_dataset_summary(dataset())

        assert all(getattr(controls, name).isEnabled() for name in ACTION_BUTTONS) and not controls.clear_fit_button.isEnabled()
        assert not controls.open_deconvolution_button.isEnabled()
        assert controls.deconvolution_status_label.text() == "Drag both ROI boundaries to define a fitting region."

    def test_the_enabled_buttons_work(self, controls):
        received = record(controls.detect_peaks_requested)
        controls.set_dataset_summary(dataset())

        controls.detect_peaks_button.click()

        assert len(received) == 1

    def test_clearing_the_dataset_resets_everything(self, controls):
        controls.set_dataset_summary(dataset())
        controls.set_peak_results([peak(1.0, 2.0)])
        controls.clear_fit_button.setEnabled(True)

        controls.set_dataset_summary(None)

        assert controls.filename_label.text() == "No data loaded"
        assert [controls.point_count_label.text(), controls.x_range_label.text(), controls.y_range_label.text()] == ["\u2014"] * 3
        assert not any(getattr(controls, name).isEnabled() for name in ACTION_BUTTONS + ("clear_fit_button",))
        assert not controls.roi_start_spin.isEnabled() and controls.roi_info_label.text() == DEFAULT_ROI_TEXT
        assert controls.deconvolution_status_label.text() == "Import data, then select an ROI on the plot."
        assert controls.peak_count_label.text() == "No peaks detected." and not controls.export_peaks_button.isEnabled()

    def test_a_new_dataset_sets_the_axis_labels_once(self, controls):
        first = dataset()
        received = record(controls.plot_settings_changed)

        controls.set_dataset_summary(first)

        assert controls.x_label_edit.currentText() == first.x_label and controls.y_label_edit.currentText() == first.y_label
        assert controls.settings.x_label == first.x_label and controls._axis_labels_dataset_id == id(first) and received

        controls.x_label_edit.setCurrentText("Time (s)")
        controls.set_dataset_summary(first)

        assert controls.x_label_edit.currentText() == "Time (s)"

        second = dataset(x_label="Wavelength (nm)", y_label="Absorbance (a.u.)")
        controls.set_dataset_summary(second)

        assert controls.x_label_edit.currentText() == "Wavelength (nm)" and controls.y_label_edit.currentText() == "Absorbance (a.u.)"
        assert controls._axis_labels_dataset_id == id(second)


class TestDeconvolutionAvailability:
    def test_the_button_and_message_follow_the_roi(self, controls):
        controls.set_deconvolution_available(True, "ROI ready.")

        assert controls.open_deconvolution_button.isEnabled() and controls.deconvolution_status_label.text() == "ROI ready."

        controls.set_deconvolution_available(0, 5)

        assert not controls.open_deconvolution_button.isEnabled() and controls.deconvolution_status_label.text() == "5"


class TestPeakResults:
    def test_peaks_are_listed_as_numbered_coordinate_pairs(self, controls):
        controls.set_peak_results([peak(520.123456, 1234.5), peak(1000.0, 3.25)])

        assert controls.peak_count_label.text() == "Detected 2 peak(s)"
        assert controls.peak_coordinates_label.text() == "P1: (520.123, 1234.5)\nP2: (1000, 3.25)"
        assert controls.export_peaks_button.isEnabled()

    @pytest.mark.parametrize("empty", [[], None])
    def test_no_peaks_restores_the_placeholders(self, controls, empty):
        controls.set_peak_results([peak(1.0, 2.0)])

        controls.set_peak_results(empty)

        assert controls.peak_count_label.text() == "No peaks detected." and controls.peak_coordinates_label.text() == "Peak coordinates will appear here."
        assert not controls.export_peaks_button.isEnabled()

    def test_any_iterable_of_peaks_is_accepted(self, controls):
        controls.set_peak_results(peak(i, i) for i in range(3))

        assert controls.peak_count_label.text() == "Detected 3 peak(s)"


class TestAxisLabels:
    def test_a_new_label_is_added_first_and_selected(self, controls):
        count = controls.x_label_edit.count()
        received = record(controls.plot_settings_changed)

        controls._set_editable_combo_text(controls.x_label_edit, "  Depth (m)  ")

        assert controls.x_label_edit.itemText(0) == "Depth (m)" and controls.x_label_edit.currentText() == "Depth (m)"
        assert controls.x_label_edit.count() == count + 1 and controls.settings.x_label == "Depth (m)" and received

    def test_an_existing_label_is_selected_without_a_duplicate(self, controls):
        count = controls.y_label_edit.count()

        controls._set_editable_combo_text(controls.y_label_edit, "Signal (a.u.)")

        assert controls.y_label_edit.currentText() == "Signal (a.u.)" and controls.y_label_edit.count() == count

    @pytest.mark.parametrize("blank", ["", "   ", None])
    def test_a_blank_label_changes_nothing(self, controls, blank):
        before = controls.x_label_edit.currentText()
        received = record(controls.plot_settings_changed)

        controls._set_editable_combo_text(controls.x_label_edit, blank if blank is not None else "")

        assert controls.x_label_edit.currentText() == before and received == []

    def test_both_defaults_are_set_together(self, controls):
        controls.set_axis_label_defaults("Frequency (THz)", "Reflectance (%)")

        assert controls.settings.x_label == "Frequency (THz)" and controls.settings.y_label == "Reflectance (%)"


class TestSettingsAndColours:
    def test_the_stored_settings_are_returned(self, controls):
        assert controls.get_plot_settings() is controls.settings

    def test_the_settings_follow_the_widgets(self, controls):
        received = record(controls.plot_settings_changed)
        controls.plot_type_combo.setCurrentText("Scatter")
        controls.title_edit.setText("My spectrum")
        controls.x_label_edit.setCurrentText("  Time (s) ")
        controls.line_width_spin.setValue(2.5)
        controls.marker_size_spin.setValue(12.0)
        controls.grid_check.setChecked(True)
        controls.legend_check.setChecked(False)

        settings = controls.get_plot_settings()

        assert (settings.plot_type, settings.title, settings.x_label) == ("Scatter", "My spectrum", "Time (s)")
        assert (settings.line_width, settings.marker_size, settings.grid_visible, settings.legend_visible) == (2.5, 12.0, True, False)
        assert received[-1][0] is settings

    def test_nothing_is_announced_while_the_panel_is_being_built(self, controls):
        controls._building = True
        received = record(controls.plot_settings_changed)

        controls.title_edit.setText("quiet")

        assert received == [] and controls.settings.title == "quiet"

    def test_a_colour_button_shows_its_colour(self, controls):
        controls._set_color_button(controls.line_color_button, "#336699")

        assert controls.line_color_button.text() == "#336699" and controls.line_color_button.property("color_value") == "#336699"
        assert "#336699" in controls.line_color_button.styleSheet()

    @pytest.mark.parametrize("target, button_name, setting", [
        ("line", "line_color_button", "line_color"), ("marker", "marker_color_button", "marker_color"),
    ])
    def test_a_chosen_colour_is_stored_shown_and_announced(self, controls, monkeypatch, target, button_name, setting):
        asked = []

        def choose(*args, **kwargs):
            asked.append(args)

            return QColor("#112233")

        monkeypatch.setattr(module.QColorDialog, "getColor", staticmethod(choose))
        button = getattr(controls, button_name)
        before = QColor(button.property("color_value")).name()
        received = record(controls.plot_settings_changed)

        button.click()

        assert asked[0][0].name() == before and asked[0][1] is controls and asked[0][2] == "Choose plot color"
        assert getattr(controls.settings, setting) == "#112233" and button.text() == "#112233" and received[-1][0] is controls.settings

    def test_cancelling_the_colour_dialog_changes_nothing(self, controls, monkeypatch):
        monkeypatch.setattr(module.QColorDialog, "getColor", staticmethod(lambda *args, **kwargs: QColor()))
        before = controls.settings.line_color
        received = record(controls.plot_settings_changed)

        controls.line_color_button.click()

        assert controls.settings.line_color == before and received == []

    def test_an_unknown_colour_target_is_rejected(self, controls):
        with pytest.raises(ValueError, match="Unknown color target: fill"):
            controls._choose_color("fill")

    def test_the_status_message_can_be_changed(self, controls):
        controls.set_status("Fitting...")

        assert controls.status_label.text() == "Fitting..."
