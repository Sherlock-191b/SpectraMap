# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D control panel, first part: sections, import and ROI controls, plot settings, baseline, peak and fit helpers."""

import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QGroupBox, QLabel, QSizePolicy, QTableWidgetItem

from spectramap.gui import one_d_controls as module
from spectramap.gui.fill_style import VIEW_FIT
from spectramap.gui.one_d_controls import X_AXIS_LABEL_PRESETS, Y_AXIS_LABEL_PRESETS, OneDControls
from spectramap.visualization.one_d_plot_settings import OneDPlotSettings

pytestmark = pytest.mark.gui


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))

    return received


@pytest.fixture
def controls(qtbot):
    widget = OneDControls()
    qtbot.addWidget(widget)

    return widget


def items(combo):
    return [combo.itemText(i) for i in range(combo.count())]


class TestConstruction:
    def test_the_initial_state(self, controls):
        assert controls._building is False and controls._axis_labels_dataset_id is None
        assert controls.minimumWidth() == 300 and controls.minimumHeight() > 0
        assert controls.sizePolicy().verticalPolicy() == QSizePolicy.Policy.MinimumExpanding

    def test_the_sections_are_titled(self, controls):
        titles = {group.title() for group in controls.findChildren(QGroupBox)}

        assert {"Project", "Import Data", "ROI", "Plot Settings"} <= titles

    def test_the_project_section_starts_empty(self, controls):
        assert controls.filename_label.text() == "No data loaded"
        assert [controls.point_count_label.text(), controls.x_range_label.text(), controls.y_range_label.text()] == ["\u2014"] * 3
        assert controls.status_label.text() == "Ready to import X-Y data." and controls.status_label.wordWrap()

    def test_the_project_rows_are_labelled(self, controls):
        texts = {label.text() for label in controls.findChildren(QLabel)}

        assert {"Dataset:", "Data points:", "X range:", "Y range:", "Status:"} <= texts

    def test_the_fill_controls_start_in_the_fit_view(self, controls):
        assert controls.fill_controls.settings().view == VIEW_FIT

    def test_fill_changes_are_announced_with_the_settings(self, controls):
        received = record(controls.fill_settings_changed)

        controls.fill_controls.changed.emit()

        assert len(received) == 1 and received[0][0] == controls.fill_controls.settings()

    def test_the_label_presets_are_distinct_and_cover_the_common_units(self):
        assert len(set(X_AXIS_LABEL_PRESETS)) == len(X_AXIS_LABEL_PRESETS) and len(set(Y_AXIS_LABEL_PRESETS)) == len(Y_AXIS_LABEL_PRESETS)
        assert "Wavelength (nm)" in X_AXIS_LABEL_PRESETS and "Intensity (a.u.)" in Y_AXIS_LABEL_PRESETS


class TestImportSection:
    def test_the_import_buttons_are_primary_and_described(self, controls):
        buttons = (controls.import_button, controls.import_separate_xy_button, controls.paste_data_button)

        assert [b.text() for b in buttons] == ["Import Data", "Import Separate X + Y", "Paste Data"]
        assert all(b.property("primary") is True for b in buttons)
        assert "two separate files" in controls.import_separate_xy_button.toolTip() and "two-column grid" in controls.paste_data_button.toolTip()

    def test_each_button_announces_its_request(self, controls):
        imports = record(controls.import_requested)
        separate = record(controls.separate_xy_import_requested)
        paste = record(controls.paste_data_requested)

        controls.import_button.click()
        controls.import_separate_xy_button.click()
        controls.paste_data_button.click()

        assert (len(imports), len(separate), len(paste)) == (1, 1, 1)

    def test_the_description_lists_the_supported_formats(self, controls):
        texts = [label.text() for label in controls.findChildren(QLabel)]

        assert any("Supported formats: CSV, TXT, DAT, and TSV." in text for text in texts)


class TestRoiSection:
    def test_the_roi_controls_start_disabled(self, controls):
        for spin in (controls.roi_start_spin, controls.roi_end_spin):
            assert (spin.minimum(), spin.maximum(), spin.decimals(), spin.singleStep()) == (0.0, 1.0, 6, 0.1) and not spin.isEnabled()

        assert not controls.roi_clear_button.isEnabled() and controls.roi_clear_button.property("danger") is True
        assert "drag the ROI boundaries" in controls.roi_info_label.text() and controls.roi_info_label.wordWrap()
        assert "Left ROI boundary" in controls.roi_start_spin.toolTip() and "Right ROI boundary" in controls.roi_end_spin.toolTip()

    def test_edits_are_ignored_while_the_controls_are_disabled(self, controls):
        received = record(controls.roi_bounds_changed)

        controls.roi_start_spin.editingFinished.emit()

        assert received == []

    def test_edits_need_both_spins_enabled(self, controls):
        received = record(controls.roi_bounds_changed)
        controls.roi_start_spin.setEnabled(True)

        controls._request_roi_bounds_change()

        assert received == []

    @pytest.mark.parametrize("spin_name", ["roi_start_spin", "roi_end_spin"])
    def test_a_finished_edit_announces_both_bounds(self, controls, spin_name):
        received = record(controls.roi_bounds_changed)
        controls.roi_start_spin.setEnabled(True)
        controls.roi_end_spin.setEnabled(True)
        controls.roi_start_spin.setValue(0.2)
        controls.roi_end_spin.setValue(0.8)

        getattr(controls, spin_name).editingFinished.emit()

        assert received == [(0.2, 0.8)] and all(isinstance(v, float) for v in received[0])

    def test_clearing_the_roi_is_announced_once_enabled(self, controls):
        received = record(controls.clear_roi_requested)

        controls.roi_clear_button.click()

        assert received == []

        controls.roi_clear_button.setEnabled(True)
        controls.roi_clear_button.click()

        assert len(received) == 1


class TestPlotSettingsSection:
    def test_the_initial_values_come_from_the_default_settings(self, controls):
        settings = controls.settings

        assert items(controls.plot_type_combo) == ["Line", "Scatter", "Line + Scatter"]
        assert controls.plot_type_combo.currentText() == settings.plot_type and controls.title_edit.text() == settings.title
        assert controls.line_color_button.text() == settings.line_color and controls.marker_color_button.text() == settings.marker_color
        assert controls.line_width_spin.value() == pytest.approx(settings.line_width, abs=0.05)
        assert controls.marker_size_spin.value() == pytest.approx(settings.marker_size, abs=0.05)
        assert controls.legend_check.isChecked() == settings.legend_visible

    def test_the_grid_starts_off(self, controls):
        assert controls.settings.grid_visible is False and not controls.grid_check.isChecked() and controls.grid_check.text() == "Show grid"
        assert controls.legend_check.text() == "Show legend"

    def test_the_spin_boxes_have_sensible_ranges(self, controls):
        assert (controls.line_width_spin.minimum(), controls.line_width_spin.maximum(), controls.line_width_spin.decimals()) == (0.1, 20.0, 1)
        assert (controls.marker_size_spin.minimum(), controls.marker_size_spin.maximum(), controls.marker_size_spin.decimals()) == (1.0, 50.0, 1)
        assert (controls.line_width_spin.singleStep(), controls.marker_size_spin.singleStep()) == (0.1, 0.5)

    def test_the_label_boxes_are_editable_and_list_the_current_label_first(self, controls):
        for combo, current, presets in (
            (controls.x_label_edit, controls.settings.x_label, X_AXIS_LABEL_PRESETS),
            (controls.y_label_edit, controls.settings.y_label, Y_AXIS_LABEL_PRESETS),
        ):
            assert combo.isEditable() and combo.currentText() == current
            assert items(combo) == [current] + [label for label in presets if label != current]

    def test_the_label_hint_explains_presets_and_math_text(self, controls):
        assert "do not convert the plotted data or units" in controls.mathtext_hint_label.text() and controls.mathtext_hint_label.wordWrap()

    def test_editing_a_control_announces_the_settings(self, controls):
        received = record(controls.plot_settings_changed)

        controls.title_edit.setText("New title")

        assert received and isinstance(received[-1][0], OneDPlotSettings) and received[-1][0].title == "New title"

    @pytest.mark.parametrize("change", [
        lambda c: c.line_width_spin.setValue(3.0),
        lambda c: c.marker_size_spin.setValue(9.0),
        lambda c: c.grid_check.setChecked(True),
        lambda c: c.legend_check.setChecked(not c.legend_check.isChecked()),
        lambda c: c.plot_type_combo.setCurrentText("Scatter"),
        lambda c: c.x_label_edit.setCurrentText("Time (s)"),
        lambda c: c.y_label_edit.setCurrentText("Normalized intensity"),
    ])
    def test_every_plot_control_announces_changes(self, controls, change):
        received = record(controls.plot_settings_changed)

        change(controls)

        assert received

    @pytest.mark.parametrize("button_name", ["line_color_button", "marker_color_button"])
    def test_the_colour_buttons_open_the_colour_dialog(self, controls, monkeypatch, button_name):
        asked = []
        monkeypatch.setattr(module.QColorDialog, "getColor", staticmethod(lambda *args, **kwargs: asked.append(True) or QColor()))

        getattr(controls, button_name).click()

        assert asked == [True]


class TestBaselineHelpers:
    def test_polynomial_shows_only_the_degree(self, controls):
        controls._update_baseline_control_visibility("Polynomial")

        assert not controls.baseline_degree_spin.isHidden()
        assert all(w.isHidden() for w in (controls.als_lambda_spin, controls.als_asymmetry_spin, controls.als_iterations_spin))

    def test_als_shows_its_three_parameters(self, controls):
        controls._update_baseline_control_visibility("ALS")

        assert controls.baseline_degree_spin.isHidden()
        assert not any(w.isHidden() for w in (controls.als_lambda_spin, controls.als_asymmetry_spin, controls.als_iterations_spin))

    def test_other_methods_show_no_extra_parameters(self, controls):
        controls._update_baseline_control_visibility("ALS")
        controls._update_baseline_control_visibility("Something else")

        assert all(w.isHidden() for w in (controls.baseline_degree_spin, controls.als_lambda_spin, controls.als_asymmetry_spin, controls.als_iterations_spin))

    def test_the_options_collect_every_baseline_setting(self, controls):
        options = controls._get_baseline_options()

        assert set(options) == {"method", "scope", "degree", "lambda", "asymmetry", "iterations"}
        assert options["method"] == controls.baseline_method_combo.currentText() and options["scope"] == controls.baseline_scope_combo.currentText()
        assert options["degree"] == controls.baseline_degree_spin.value() and isinstance(options["degree"], int)
        assert options["lambda"] == controls.als_lambda_spin.value() and isinstance(options["lambda"], float)
        assert options["asymmetry"] == controls.als_asymmetry_spin.value() and isinstance(options["asymmetry"], float)
        assert options["iterations"] == controls.als_iterations_spin.value() and isinstance(options["iterations"], int)

    def test_preview_and_apply_carry_the_current_options(self, controls):
        previews = record(controls.baseline_preview_requested)
        applies = record(controls.baseline_apply_requested)

        controls._request_baseline_preview()
        controls._request_baseline_apply()

        assert previews == [(controls._get_baseline_options(),)] and applies == [(controls._get_baseline_options(),)]


class TestPeakControlLabels:
    @pytest.fixture
    def sliders(self, controls):
        controls.minimum_height_slider.setRange(0, 1000)
        controls.peak_spacing_slider.setRange(0, 100)

        return controls

    def test_zero_height_means_automatic(self, sliders):
        sliders.minimum_height_slider.setValue(0)

        sliders._update_peak_control_labels()

        assert sliders.minimum_height_value_label.text() == "Automatic / no minimum"

    def test_a_height_is_shown_as_a_share_of_the_y_range(self, sliders):
        sliders.minimum_height_slider.setValue(250)

        sliders._update_peak_control_labels()

        assert sliders.minimum_height_value_label.text() == "Strength: 25% of displayed Y range"

    @pytest.mark.parametrize("value, text", [
        (0, "Very close together"), (10, "Very close together"), (11, "Moderately separated"), (35, "Moderately separated"),
        (36, "Well separated"), (70, "Well separated"), (71, "Far apart"), (100, "Far apart"),
    ])
    def test_the_spacing_is_described_in_words(self, sliders, value, text):
        sliders.peak_spacing_slider.setValue(value)

        sliders._update_peak_control_labels()

        assert sliders.peak_spacing_value_label.text() == text

    def test_moving_a_slider_refreshes_the_labels(self, sliders):
        sliders.peak_spacing_slider.setValue(90)
        sliders.minimum_height_slider.setValue(500)

        assert sliders.peak_spacing_value_label.text() in ("Far apart", "Well separated", "Moderately separated", "Very close together")

    def test_the_detection_request_carries_the_simplified_options(self, sliders):
        received = record(sliders.detect_peaks_requested)
        sliders.minimum_height_slider.setValue(250)
        sliders.peak_spacing_slider.setValue(40)
        sliders.ignore_sharp_noise_check.setChecked(True)

        sliders._request_peak_detection()

        assert received == [({
            "scope": sliders.peak_scope_combo.currentText(), "height_fraction": 0.25, "spacing_level": 40, "ignore_sharp_noise": True,
        },)]

    def test_the_noise_option_can_be_off(self, sliders):
        received = record(sliders.detect_peaks_requested)
        sliders.ignore_sharp_noise_check.setChecked(False)

        sliders._request_peak_detection()

        assert received[0][0]["ignore_sharp_noise"] is False


class TestFitHelpers:
    def test_the_fit_options_collect_the_visible_choices(self, controls):
        options = controls._fit_options()

        assert options == {
            "model_name": controls.fit_model_combo.currentText(), "fit_data_source": controls.fit_data_source_combo.currentText(),
            "baseline_mode": controls.fit_baseline_combo.currentText(), "peak_count": int(controls.fit_peak_count_spin.value()),
        }

    def test_an_automatic_fit_request_has_no_seed_parameters(self, controls, monkeypatch):
        received = record(controls.run_fit_requested)
        controls.fit_seeding_combo.blockSignals(True)
        controls.fit_seeding_combo.setCurrentIndex(0)
        controls.fit_pick_button.setChecked(True)

        controls._request_fit()

        options = received[0][0]
        assert options["seeding"] == controls.fit_seeding_combo.currentText() and "seed_parameters" not in options
        assert not controls.fit_pick_button.isChecked() and options["model_name"] == controls.fit_model_combo.currentText()

    def manual(self, controls, monkeypatch, reader):
        calls = []
        monkeypatch.setattr(controls, "_fit_options", lambda: {"model_name": "Pseudo-Voigt", "peak_count": 2})
        monkeypatch.setattr(controls.fit_seed_table, "read_seeds", lambda *args: calls.append(args) or reader())
        controls.fit_seeding_combo.blockSignals(True)
        controls.fit_seeding_combo.setCurrentText("Manual")

        return calls

    def test_manual_seeds_are_read_from_the_table(self, controls, monkeypatch):
        received = record(controls.run_fit_requested)
        calls = self.manual(controls, monkeypatch, lambda: [{"center": 1.0}])

        controls._request_fit()

        assert calls == [(2, True)] and received[0][0]["seeding"] == "Manual" and received[0][0]["seed_parameters"] == [{"center": 1.0}]

    def test_invalid_manual_seeds_are_reported_with_the_request(self, controls, monkeypatch):
        received = record(controls.run_fit_requested)

        def bad():
            raise ValueError("Peak 2 needs a width")

        self.manual(controls, monkeypatch, bad)

        controls._request_fit()

        assert received[0][0]["seed_error"] == "Peak 2 needs a width" and "seed_parameters" not in received[0][0]

    @pytest.fixture
    def seeding(self, controls, monkeypatch):
        controls.fills, controls.emitted = [], []
        monkeypatch.setattr(controls, "_request_fit_seed_fill", lambda: controls.fills.append(True))
        monkeypatch.setattr(controls, "_emit_fit_seed_centers", lambda: controls.emitted.append(True))

        return controls

    def test_choosing_manual_seeding_shows_the_seed_table(self, seeding):
        seeding.fit_seed_table.setRowCount(int(seeding.fit_peak_count_spin.value()))

        seeding._fit_seeding_changed("Manual")

        assert not seeding.fit_seed_widget.isHidden() and seeding.fills == [] and seeding.emitted == [True]

    def test_a_table_with_the_wrong_row_count_asks_for_a_fill(self, seeding):
        seeding.fit_seed_table.setRowCount(int(seeding.fit_peak_count_spin.value()) + 1)

        seeding._fit_seeding_changed("Manual")

        assert seeding.fills == [True]

    def test_leaving_manual_seeding_hides_the_table_and_stops_picking(self, seeding):
        seeding.fit_pick_button.setChecked(True)

        seeding._fit_seeding_changed("Automatic")

        assert seeding.fit_seed_widget.isHidden() and not seeding.fit_pick_button.isChecked()
        assert seeding.fills == [] and seeding.emitted == [True]

    def test_automatic_seeds_are_shown_for_the_current_peak_count(self, seeding, monkeypatch):
        calls = []
        monkeypatch.setattr(seeding.fit_seed_table, "set_seeds", lambda *args: calls.append(args))
        seeds = [{"center": 1.0}]

        seeding.set_fit_seed_rows(seeds)

        assert calls == [(int(seeding.fit_peak_count_spin.value()), seeds)] and seeding.emitted == [True]

    def test_without_manual_seeding_there_are_no_seed_centers(self, controls):
        controls.fit_seeding_combo.blockSignals(True)
        controls.fit_seeding_combo.setCurrentIndex(0)

        assert controls.fit_seeding_combo.currentText() != "Manual" and controls._current_fit_seed_centers() == []

    def test_manual_seed_centers_are_read_from_the_first_column(self, controls):
        controls.fit_seeding_combo.blockSignals(True)
        controls.fit_seeding_combo.setCurrentText("Manual")
        table = controls.fit_seed_table
        table.setRowCount(4)
        table.setItem(0, 0, QTableWidgetItem("520.5"))
        table.setItem(1, 0, QTableWidgetItem("abc"))
        table.setItem(3, 0, QTableWidgetItem("1.5e3"))

        assert controls._current_fit_seed_centers() == [520.5, 1500.0]
