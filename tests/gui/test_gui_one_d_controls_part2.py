# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D control panel, second part: seed table sync, and the baseline, peak, fitting, deconvolution and export sections."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGroupBox, QLabel, QTableWidgetItem

from spectramap.gui.one_d_controls import OneDControls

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


def manual_table(controls, rows):
    """Switch to manual seeding quietly and fill the table: (center, height, fwhm, height_fixed, fwhm_fixed)."""
    controls.fit_seeding_combo.blockSignals(True)
    controls.fit_seeding_combo.setCurrentText("Manual")
    table = controls.fit_seed_table

    if table.columnCount() < 3:
        table.setColumnCount(3)

    table.syncing = True
    table.setRowCount(len(rows))

    for row, (center, height, fwhm, height_fixed, fwhm_fixed) in enumerate(rows):
        table.setItem(row, 0, QTableWidgetItem(center))

        for column, text, fixed in ((1, height, height_fixed), (2, fwhm, fwhm_fixed)):
            item = QTableWidgetItem(text)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if fixed else Qt.CheckState.Unchecked)
            table.setItem(row, column, item)

    table.syncing = False

    return table


class TestSeedCentres:
    def test_the_current_centres_are_announced(self, controls):
        received = record(controls.fit_seed_centers_changed)
        manual_table(controls, [("10", "1", "2", False, False), ("20", "1", "2", False, False)])

        controls._emit_fit_seed_centers()

        assert received == [([10.0, 20.0],)]

    def test_without_manual_seeding_an_empty_list_is_announced(self, controls):
        received = record(controls.fit_seed_centers_changed)

        controls._emit_fit_seed_centers()

        assert received == [([],)]

    def test_a_user_edit_announces_the_centres(self, controls):
        manual_table(controls, [("10", "1", "2", False, False)])
        received = record(controls.fit_seed_centers_changed)

        controls.fit_seed_table.item(0, 0).setText("12.5")

        assert received and received[-1] == ([12.5],)

    def test_programmatic_changes_are_not_announced(self, controls):
        manual_table(controls, [("10", "1", "2", False, False)])
        received = record(controls.fit_seed_centers_changed)
        controls.fit_seed_table.syncing = True

        controls._fit_seed_item_changed(None)
        controls.fit_seed_table.syncing = False

        assert received == []

        controls._fit_seed_item_changed(None)

        assert received == [([10.0],)]


class TestPickedCentres:
    ROWS = [("10", "7", "3", True, False), ("2.5", "8", "4", False, True)]

    def test_the_centre_of_the_current_row_is_replaced_and_unfixed_cells_are_cleared(self, controls):
        table = manual_table(controls, self.ROWS)
        table.setCurrentCell(0, 0)
        received = record(controls.fit_seed_centers_changed)

        controls.apply_picked_fit_center(520.123456789, 99.0)

        assert table.item(0, 0).text() == "520.123" and table.item(0, 1).text() == "7" and table.item(0, 2).text() == ""
        assert table.item(1, 2).text() == "4" and table.syncing is False
        assert received == [([520.123, 2.5],)]

    def test_the_selection_moves_on_to_the_next_row(self, controls):
        table = manual_table(controls, self.ROWS)
        table.setCurrentCell(0, 0)

        controls.apply_picked_fit_center(1.0)

        assert table.currentRow() == 1

    def test_the_last_row_stays_selected(self, controls):
        table = manual_table(controls, self.ROWS)
        table.setCurrentCell(1, 0)

        controls.apply_picked_fit_center(1.0)

        assert table.currentRow() == 1 and table.item(1, 0).text() == "1"

    def test_without_a_current_row_the_first_row_is_used(self, controls):
        table = manual_table(controls, self.ROWS)
        table.setCurrentCell(-1, -1)

        controls.apply_picked_fit_center(3.0)

        assert table.item(0, 0).text() == "3"

    def test_an_empty_table_ignores_the_pick(self, controls):
        manual_table(controls, [])
        received = record(controls.fit_seed_centers_changed)

        controls.apply_picked_fit_center(3.0)

        assert received == []

    def test_the_pick_button_follows_the_toolbar_mode_silently(self, controls):
        received = record(controls.fit_pick_toggled)

        controls.set_fit_pick_checked("pick")

        assert controls.fit_pick_button.isChecked() and received == []

        controls.set_fit_pick_checked("zoom")

        assert not controls.fit_pick_button.isChecked() and received == []

    def test_clicking_the_pick_button_is_announced(self, controls):
        received = record(controls.fit_pick_toggled)

        controls.fit_pick_button.click()
        controls.fit_pick_button.click()

        assert received == [(True,), (False,)]


class TestSeedRefill:
    def test_changing_the_peak_count_refills_the_manual_table(self, controls):
        controls.fit_seeding_combo.setCurrentText("Manual")
        received = record(controls.fit_seed_fill_requested)

        controls.fit_peak_count_spin.setValue(3)

        assert received and received[-1][0]["peak_count"] == 3 and received[-1][0]["model_name"] == controls.fit_model_combo.currentText()

    def test_with_automatic_seeding_the_peak_count_does_nothing(self, controls):
        received = record(controls.fit_seed_fill_requested)

        controls.fit_peak_count_spin.setValue(3)

        assert received == []

    def test_choosing_manual_with_the_wrong_row_count_asks_for_seeds(self, controls):
        controls.fit_seed_table.setRowCount(0)
        received = record(controls.fit_seed_fill_requested)

        controls.fit_seeding_combo.setCurrentText("Manual")

        assert received and not controls.fit_seed_widget.isHidden()

    def test_the_fill_button_asks_for_seeds(self, controls):
        received = record(controls.fit_seed_fill_requested)

        controls.fit_fill_seeds_button.click()

        assert received == [(controls._fit_options(),)]

    @pytest.mark.parametrize("model, expected", [("Pseudo-Voigt", True), ("Gaussian", False), ("Lorentzian", False)])
    def test_the_mixing_column_follows_the_model(self, controls, monkeypatch, model, expected):
        calls = []
        monkeypatch.setattr(controls.fit_seed_table, "show_mixing", calls.append)
        controls.fit_model_combo.blockSignals(True)
        controls.fit_model_combo.setCurrentText("Gaussian" if model != "Gaussian" else "Lorentzian")
        controls.fit_model_combo.blockSignals(False)

        controls.fit_model_combo.setCurrentText(model)

        assert calls == [expected]


class TestBaselineSection:
    def test_the_choices_and_default_values(self, controls):
        assert items(controls.baseline_method_combo) == ["None", "Linear", "Polynomial", "ALS"]
        assert items(controls.baseline_scope_combo) == ["Full Dataset", "Selected ROI"]
        assert (controls.baseline_degree_spin.minimum(), controls.baseline_degree_spin.maximum(), controls.baseline_degree_spin.value()) == (1, 12, 2)
        assert (controls.als_lambda_spin.minimum(), controls.als_lambda_spin.maximum(), controls.als_lambda_spin.value()) == (1.0, 1e12, 1e6)
        assert (controls.als_asymmetry_spin.minimum(), controls.als_asymmetry_spin.maximum(), controls.als_asymmetry_spin.value()) == (0.0001, 0.9999, 0.01)
        assert (controls.als_asymmetry_spin.decimals(), controls.als_asymmetry_spin.singleStep()) == (4, 0.001)
        assert (controls.als_iterations_spin.minimum(), controls.als_iterations_spin.maximum(), controls.als_iterations_spin.value()) == (1, 100, 10)
        assert controls.als_lambda_spin.singleStep() == 1e5

    def test_the_buttons_start_disabled_and_are_styled(self, controls):
        assert [b.text() for b in (controls.baseline_preview_button, controls.baseline_apply_button, controls.baseline_reset_button)] == [
            "Preview Baseline", "Apply Baseline", "Reset Baseline",
        ]
        assert not any(b.isEnabled() for b in (controls.baseline_preview_button, controls.baseline_apply_button, controls.baseline_reset_button))
        assert controls.baseline_apply_button.property("primary") is True and controls.baseline_reset_button.property("danger") is True
        assert controls.baseline_info_label.wordWrap()

    def test_no_method_hides_every_parameter(self, controls):
        assert controls.baseline_method_combo.currentText() == "None"
        assert all(w.isHidden() for w in (controls.baseline_degree_spin, controls.als_lambda_spin, controls.als_asymmetry_spin, controls.als_iterations_spin))

    def test_choosing_a_method_shows_its_parameters(self, controls):
        controls.baseline_method_combo.setCurrentText("Polynomial")

        assert not controls.baseline_degree_spin.isHidden() and controls.als_lambda_spin.isHidden()

        controls.baseline_method_combo.setCurrentText("ALS")

        assert controls.baseline_degree_spin.isHidden() and not controls.als_lambda_spin.isHidden() and not controls.als_iterations_spin.isHidden()

    def test_preview_and_apply_announce_the_chosen_options(self, controls):
        previews = record(controls.baseline_preview_requested)
        applies = record(controls.baseline_apply_requested)
        controls.baseline_method_combo.setCurrentText("Polynomial")
        controls.baseline_scope_combo.setCurrentText("Selected ROI")
        controls.baseline_degree_spin.setValue(3)
        controls.baseline_preview_button.setEnabled(True)
        controls.baseline_apply_button.setEnabled(True)

        controls.baseline_preview_button.click()
        controls.baseline_apply_button.click()

        expected = {"method": "Polynomial", "scope": "Selected ROI", "degree": 3, "lambda": 1e6, "asymmetry": 0.01, "iterations": 10}
        assert previews == [(expected,)] and applies == [(expected,)]

    def test_reset_is_announced(self, controls):
        received = record(controls.baseline_reset_requested)
        controls.baseline_reset_button.setEnabled(True)

        controls.baseline_reset_button.click()

        assert len(received) == 1


class TestPeakDetectionSection:
    def test_the_widgets_and_their_starting_state(self, controls):
        assert items(controls.peak_scope_combo) == ["Full Dataset", "Selected ROI"]
        assert (controls.minimum_height_slider.minimum(), controls.minimum_height_slider.maximum(), controls.minimum_height_slider.value()) == (0, 1000, 0)
        assert (controls.peak_spacing_slider.minimum(), controls.peak_spacing_slider.maximum(), controls.peak_spacing_slider.value()) == (1, 100, 1)
        assert controls.minimum_height_value_label.text() == "Automatic / no minimum" and controls.peak_spacing_value_label.text() == "Very close together"
        assert controls.ignore_sharp_noise_check.text() == "Ignore sharp single-point noise spikes" and not controls.ignore_sharp_noise_check.isChecked()
        assert controls.peak_count_label.text() == "No peaks detected." and controls.peak_coordinates_label.text() == "Peak coordinates will appear here."
        assert controls.peak_coordinates_label.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse

    def test_the_buttons_start_disabled_and_are_styled(self, controls):
        buttons = (controls.detect_peaks_button, controls.export_peaks_button, controls.clear_peaks_button)

        assert [b.text() for b in buttons] == ["Detect Peaks", "Export Peaks CSV", "Clear Peaks"]
        assert not any(b.isEnabled() for b in buttons)
        assert controls.detect_peaks_button.property("primary") is True and controls.clear_peaks_button.property("danger") is True

    def test_the_sliders_update_their_labels_live(self, controls):
        controls.minimum_height_slider.setValue(500)
        controls.peak_spacing_slider.setValue(20)

        assert controls.minimum_height_value_label.text() == "Strength: 50% of displayed Y range"
        assert controls.peak_spacing_value_label.text() == "Moderately separated"

    def test_detection_announces_the_default_options(self, controls):
        received = record(controls.detect_peaks_requested)
        controls.detect_peaks_button.setEnabled(True)

        controls.detect_peaks_button.click()

        assert received == [({"scope": "Full Dataset", "height_fraction": 0.0, "spacing_level": 1, "ignore_sharp_noise": False},)]

    def test_clear_and_export_are_announced(self, controls):
        cleared = record(controls.clear_peaks_requested)
        exported = record(controls.export_peaks_requested)
        controls.clear_peaks_button.setEnabled(True)
        controls.export_peaks_button.setEnabled(True)

        controls.clear_peaks_button.click()
        controls.export_peaks_button.click()

        assert len(cleared) == 1 and len(exported) == 1


class TestFittingSection:
    def test_the_choices_and_defaults(self, controls):
        assert items(controls.fit_model_combo) == ["Lorentzian", "Gaussian", "Pseudo-Voigt"]
        assert items(controls.fit_data_source_combo) == ["Raw ROI data", "Baseline-corrected ROI data"]
        assert items(controls.fit_baseline_combo) == ["Linear", "Constant", "None"]
        assert items(controls.fit_seeding_combo) == ["Auto", "Manual"]
        assert controls._fit_options() == {
            "model_name": "Lorentzian", "fit_data_source": "Raw ROI data", "baseline_mode": "Constant", "peak_count": 1,
        }
        assert (controls.fit_peak_count_spin.minimum(), controls.fit_peak_count_spin.maximum(), controls.fit_peak_count_spin.decimals()) == (1, 5, 0)
        assert controls.fit_seeding_combo.currentText() == "Auto" and controls.fit_seed_widget.isHidden()

    def test_the_buttons_and_hints(self, controls):
        assert (controls.run_fit_button.text(), controls.clear_fit_button.text()) == ("Run ROI Fit", "Clear Fit")
        assert not controls.run_fit_button.isEnabled() and not controls.clear_fit_button.isEnabled()
        assert controls.run_fit_button.property("primary") is True and controls.clear_fit_button.property("danger") is True
        assert controls.fit_pick_button.isCheckable() and controls.fit_pick_button.text() == "Pick Centers on Preview"
        assert controls.fit_fill_seeds_button.text() == "Fill Automatically"
        assert "Raw ROI data fits a local baseline" in controls.fit_data_source_hint.text() and controls.fit_data_source_hint.wordWrap()
        assert controls.fit_peak_count_label.wordWrap()

    def test_running_a_fit_announces_the_options_with_the_seeding_mode(self, controls):
        received = record(controls.run_fit_requested)
        controls.run_fit_button.setEnabled(True)
        controls.fit_model_combo.setCurrentText("Gaussian")
        controls.fit_baseline_combo.setCurrentText("Linear")

        controls.run_fit_button.click()

        assert received == [({
            "model_name": "Gaussian", "fit_data_source": "Raw ROI data", "baseline_mode": "Linear", "peak_count": 1, "seeding": "Auto",
        },)]

    def test_clearing_the_fit_is_announced(self, controls):
        received = record(controls.clear_fit_requested)
        controls.clear_fit_button.setEnabled(True)

        controls.clear_fit_button.click()

        assert len(received) == 1

    def test_manual_seeding_reveals_the_seed_table_and_auto_hides_it_again(self, controls):
        controls.fit_seeding_combo.setCurrentText("Manual")

        assert not controls.fit_seed_widget.isHidden()

        controls.fit_seeding_combo.setCurrentText("Auto")

        assert controls.fit_seed_widget.isHidden()


class TestDeconvolutionAndExportSections:
    def test_the_deconvolution_entry_point(self, controls):
        button = controls.open_deconvolution_button

        assert button.text() == "Open ROI Deconvolution..." and not button.isEnabled() and button.property("primary") is True
        assert controls.deconvolution_status_label.text() == "Select an ROI on the main plot first." and controls.deconvolution_status_label.wordWrap()

    def test_opening_the_deconvolution_window_is_announced(self, controls):
        received = record(controls.open_deconvolution_requested)
        controls.open_deconvolution_button.setEnabled(True)

        controls.open_deconvolution_button.click()

        assert len(received) == 1

    def test_the_export_buttons_start_disabled(self, controls):
        assert (controls.export_data_button.text(), controls.export_figure_button.text()) == ("Export Data CSV...", "Export Figure...")
        assert not controls.export_data_button.isEnabled() and not controls.export_figure_button.isEnabled()

    def test_the_export_requests_are_announced(self, controls):
        data = record(controls.export_data_requested)
        figure = record(controls.export_figure_requested)
        controls.export_data_button.setEnabled(True)
        controls.export_figure_button.setEnabled(True)

        controls.export_data_button.click()
        controls.export_figure_button.click()

        assert len(data) == 1 and len(figure) == 1

    def test_every_section_is_present(self, controls):
        titles = {group.title() for group in controls.findChildren(QGroupBox)}

        assert {"Baseline Correction", "Peak Detection", "ROI Peak Fitting", "Deconvolution", "Export"} <= titles

    def test_the_peak_detection_labels_are_present(self, controls):
        texts = {label.text() for label in controls.findChildren(QLabel)}

        assert {"Minimum Height", "Distance Between Peaks", "Detects peak locations only. It does not fit any peak function."} <= texts
