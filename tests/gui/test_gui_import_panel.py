# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 2D import panel, first half: construction, representative spectrum, ROI, peaks and target choice."""

from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QCheckBox, QGroupBox, QPushButton, QTableWidget

from spectramap.core.constants import FITTING_MODELS
from spectramap.gui.import_panel import ImportPanel

pytestmark = pytest.mark.gui


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))

    return received


def peak(peak_id, x_position, y_position, approved=True):
    return SimpleNamespace(peak_id=peak_id, x_position=x_position, y_position=y_position, approved=approved)


PEAKS = [peak(1, 100.5, 10.0), peak(2, 200.25, 20.0, approved=False), peak(3, 1234.56789, 30.5)]


@pytest.fixture
def panel(qtbot):
    widget = ImportPanel()
    qtbot.addWidget(widget)

    return widget


def combo_items(combo):
    return [combo.itemText(i) for i in range(combo.count())]


class TestConstruction:
    def test_no_files_or_dataset_at_start(self, panel):
        assert panel.file_paths == {"header": None, "x": None, "y": None}
        assert set(panel.file_status_labels) == {"header", "x", "y"}
        assert all(label.text() == "Not selected" for label in panel.file_status_labels.values())
        assert panel.validation_label.text() == "No dataset selected" and panel._validation_is_valid is False
        assert panel.header_information_label.text() == "No dataset loaded"
        assert panel.workflow_status_label.text() == "Import data to begin."

    def test_the_workflow_sections_are_numbered(self, panel):
        titles = sorted(group.title() for group in panel.findChildren(QGroupBox))

        assert titles == sorted([
            "1. Import", "2. Dataset validation", "3. Representative spectrum", "4. ROI selection", "5. Peak detection",
            "6. Target peak", "7. Calibration", "8. Peak model, baseline and heat map", "9. Deconvolution (separate workflow)",
        ])

    def test_each_file_has_a_choose_button(self, panel):
        assert [b.text() for b in panel.findChildren(QPushButton)].count("Choose...") == 3

    def test_the_panel_is_wide_enough(self, panel):
        assert panel.minimumWidth() == 400

    def test_fitting_choices(self, panel):
        assert combo_items(panel.model_combo) == list(FITTING_MODELS)
        assert combo_items(panel.baseline_combo) == ["Constant", "Linear", "Polynomial degree 2"]
        assert panel.baseline_combo.currentText() == "Constant"

    def test_calibration_choices_start_disabled(self, panel):
        assert combo_items(panel.calibration_method_combo) == [
            "None / Raw relative axis", "Rayleigh zero-reference", "Known reference within a range",
        ]
        assert panel.calibration_method_combo.currentText() == "None / Raw relative axis"
        assert not panel.calibration_method_combo.isEnabled()
        for widget in (panel.reference_minimum_spin, panel.reference_maximum_spin, panel.known_reference_value):
            assert not widget.isEnabled() and widget.decimals() == 6
        assert not panel.calibration_apply_button.isEnabled() and not panel.calibration_clear_button.isEnabled()
        assert (panel.calibration_apply_button.text(), panel.calibration_clear_button.text()) == ("Apply calibration", "Clear calibration")

    def test_actions_start_disabled(self, panel):
        assert not panel.generate_button.isEnabled() and panel.generate_button.text() == "Generate heat map"
        assert not panel.deconvolution_button.isEnabled() and panel.deconvolution_button.text() == "Open deconvolution..."
        assert panel.generate_button.toolTip() and panel.deconvolution_button.toolTip()

    def test_the_action_buttons_raise_their_requests(self, panel):
        requests = {
            "generate_button": record(panel.generate_requested),
            "deconvolution_button": record(panel.deconvolution_requested),
            "calibration_apply_button": record(panel.calibration_apply_requested),
            "calibration_clear_button": record(panel.calibration_clear_requested),
            "roi_undo_button": record(panel.roi_undo_requested),
            "clear_peaks_button": record(panel.peak_clear_requested),
            "add_peak_button": record(panel.peak_manual_add_requested),
        }

        for name, received in requests.items():
            button = getattr(panel, name)
            button.setEnabled(True)
            button.click()

            assert received == [()], name


class TestRepresentativeSpectrum:
    def test_the_default_is_the_median(self, panel):
        assert combo_items(panel.representative_mode_combo) == ["Mean spectrum", "Median spectrum", "Selected pixel"]
        assert panel.representative_mode_combo.currentText() == "Median spectrum"

    @pytest.mark.parametrize("text, mode", [("Mean spectrum", "mean"), ("Selected pixel", "selected_pixel"), ("Median spectrum", "median")])
    def test_choosing_a_source_announces_its_internal_name(self, panel, text, mode):
        panel.representative_mode_combo.setCurrentText("Mean spectrum" if text == "Median spectrum" else "Median spectrum")
        received = record(panel.representative_mode_changed)

        panel.representative_mode_combo.setCurrentText(text)

        assert received == [(mode,)]

    def test_an_unknown_source_means_the_median(self, panel):
        received = record(panel.representative_mode_changed)

        panel._representative_mode_changed("Something else")

        assert received == [("median",)]


class TestRoi:
    def test_the_roi_starts_disabled_and_explained(self, panel):
        for spin in (panel.roi_start_spin, panel.roi_end_spin):
            assert not spin.isEnabled() and spin.decimals() == 6 and spin.toolTip()
            assert (spin.minimum(), spin.maximum()) == (-1_000_000_000.0, 1_000_000_000.0)
        assert not panel.roi_undo_button.isEnabled() and panel.roi_undo_button.text() == "Clear ROI"
        assert panel.roi_undo_button.property("danger") is True
        assert panel.roi_info_label.text().startswith("Enter Start and End values to create an ROI")

    def test_the_limits_can_be_set_without_announcing_them(self, panel):
        shown = record(panel.roi_show_requested)

        panel.set_roi_limits(2, 5.5)

        assert (panel.roi_start_spin.value(), panel.roi_end_spin.value()) == (2.0, 5.5)
        assert panel.roi_start_spin.isEnabled() and panel.roi_end_spin.isEnabled() and shown == []

    def test_later_edits_are_still_announced(self, panel):
        panel.set_roi_limits(2, 5)
        shown = record(panel.roi_show_requested)

        panel.roi_end_spin.setValue(6)
        panel.roi_end_spin.editingFinished.emit()

        assert shown == [(2.0, 6.0)]

    def test_a_reversed_roi_is_announced_in_order(self, panel):
        panel.set_roi_limits(8, 3)
        shown = record(panel.roi_show_requested)

        panel._request_show_roi()

        assert shown == [(3.0, 8.0)]

    def test_enabling_the_roi_prefills_the_inner_eighty_percent(self, panel):
        panel.enable_roi_controls(100, 0)

        assert panel._roi_full_range == (0.0, 100.0)
        assert (panel.roi_start_spin.minimum(), panel.roi_start_spin.maximum()) == (0.0, 100.0)
        assert (panel.roi_end_spin.minimum(), panel.roi_end_spin.maximum()) == (0.0, 100.0)
        assert (panel.roi_start_spin.value(), panel.roi_end_spin.value()) == (10.0, 90.0)
        assert panel.roi_start_spin.isEnabled() and not panel.roi_undo_button.isEnabled()

    def test_resetting_without_a_range_does_nothing(self, panel):
        panel.reset_roi_defaults()

        assert not panel.roi_start_spin.isEnabled() and panel._roi_full_range is None

    def test_resetting_restores_the_defaults_and_clears_the_active_state(self, panel):
        panel.enable_roi_controls(0, 10)
        panel.set_roi_limits(2, 3)
        panel.set_roi_active(True)

        panel.reset_roi_defaults()

        assert (panel.roi_start_spin.value(), panel.roi_end_spin.value()) == (1.0, 9.0) and not panel.roi_undo_button.isEnabled()

    def test_an_active_roi_enables_clearing_and_changes_the_hint(self, panel):
        panel.set_roi_active(True)

        assert panel.roi_undo_button.isEnabled() and panel.roi_info_label.text().startswith("Drag the vertical boundaries")

        panel.set_roi_active(False)

        assert not panel.roi_undo_button.isEnabled() and panel.roi_info_label.text().startswith("Enter Start and End values")

    def test_the_roi_controls_can_be_switched_off(self, panel):
        panel.enable_roi_controls(0, 10)
        panel.set_roi_active(True)

        panel.disable_roi_controls()

        assert not panel.roi_start_spin.isEnabled() and not panel.roi_end_spin.isEnabled() and not panel.roi_undo_button.isEnabled()


class TestPeakDetection:
    def test_the_sliders_and_table_start_idle(self, panel):
        sliders = (panel.peak_prominence_slider, panel.peak_distance_slider, panel.peak_width_slider)

        assert [(s.minimum(), s.maximum(), s.value()) for s in sliders] == [(0, 1000, 0), (1, 200, 1), (1, 100, 1)]
        assert not any(s.isEnabled() for s in sliders) and not panel.detect_peaks_button.isEnabled()
        assert panel.detect_peaks_button.text() == "Detect peaks" and panel.clear_peaks_button.text() == "Clear peaks"
        assert not panel.add_peak_button.isEnabled() and panel.add_peak_button.text() == "Add peak manually"

    def test_the_peak_table_layout(self, panel):
        table = panel.peak_table

        assert table.columnCount() == 5 and table.rowCount() == 0
        assert [table.horizontalHeaderItem(i).text() for i in range(5)] == ["Keep", "Peak", "Position", "Intensity", "Remove"]
        assert (table.minimumHeight(), table.maximumHeight()) == (120, 240)
        assert table.editTriggers() == QTableWidget.EditTrigger.NoEditTriggers
        assert table.selectionBehavior() == QTableWidget.SelectionBehavior.SelectRows and table.alternatingRowColors()

    def test_detection_can_be_enabled_and_disabled(self, panel):
        panel.enable_peak_detection(True)

        assert all(w.isEnabled() for w in (panel.peak_prominence_slider, panel.peak_distance_slider, panel.peak_width_slider, panel.detect_peaks_button))

        panel.add_peak_button.setEnabled(True)
        panel.enable_peak_detection(False)

        assert not any(w.isEnabled() for w in (panel.peak_prominence_slider, panel.peak_distance_slider, panel.peak_width_slider, panel.detect_peaks_button))
        assert not panel.add_peak_button.isEnabled()

    def test_enabling_detection_leaves_manual_adding_alone(self, panel):
        panel.enable_peak_detection(True)

        assert not panel.add_peak_button.isEnabled()

    def test_the_detection_settings_are_announced(self, panel):
        panel.enable_peak_detection(True)
        requested = record(panel.peak_detection_requested)

        panel.detect_peaks_button.click()
        panel.peak_prominence_slider.setValue(250)
        panel.peak_distance_slider.setValue(5)
        panel.peak_width_slider.setValue(3)
        panel.detect_peaks_button.click()

        assert requested == [
            ({"prominence_fraction": 0.0, "minimum_distance_points": 1, "minimum_width_points": 1},),
            ({"prominence_fraction": 0.25, "minimum_distance_points": 5, "minimum_width_points": 3},),
        ]


class TestPeakTable:
    def test_no_peaks_clears_everything(self, panel):
        panel.set_detected_peaks(PEAKS)

        panel.set_detected_peaks([])

        assert panel.peak_table.rowCount() == 0 and panel.target_peak_combo.count() == 0
        assert not panel.target_peak_combo.isEnabled()
        assert not panel.add_peak_button.isEnabled() and not panel.clear_peaks_button.isEnabled()

    def test_every_peak_gets_a_row(self, panel):
        panel.set_detected_peaks(PEAKS)

        table = panel.peak_table
        assert table.rowCount() == 3
        assert [table.item(r, 1).text() for r in range(3)] == ["Peak 1", "Peak 2", "Peak 3"]
        assert [table.item(r, 2).text() for r in range(3)] == ["100.5", "200.25", "1234.57"]
        assert [table.item(r, 3).text() for r in range(3)] == ["10", "20", "30.5"]
        assert [table.cellWidget(r, 0).isChecked() for r in range(3)] == [True, False, True]
        assert all(table.cellWidget(r, 4).text() == "Remove" for r in range(3))
        assert panel.add_peak_button.isEnabled() and panel.clear_peaks_button.isEnabled()

    def test_only_kept_peaks_can_be_the_target(self, panel):
        targets = record(panel.target_peak_changed)

        panel.set_detected_peaks(PEAKS)

        combo = panel.target_peak_combo
        assert combo_items(combo) == ["Peak 1 (100.5)", "Peak 3 (1234.57)"]
        assert [combo.itemData(i) for i in range(2)] == [1, 3] and combo.isEnabled()
        assert panel.get_selected_target_peak_id() == 1 and targets == []

    def test_peaks_that_are_all_rejected_leave_no_target(self, panel):
        panel.set_detected_peaks([peak(1, 10.0, 1.0, approved=False)])

        assert panel.peak_table.rowCount() == 1 and not panel.target_peak_combo.isEnabled()
        assert panel.get_selected_target_peak_id() is None and panel.add_peak_button.isEnabled()

    def test_a_new_list_replaces_the_old_rows(self, panel):
        panel.set_detected_peaks(PEAKS)

        panel.set_detected_peaks(PEAKS[:1])

        assert panel.peak_table.rowCount() == 1 and panel.target_peak_combo.count() == 1

    def test_choosing_a_target_announces_its_id(self, panel):
        panel.set_detected_peaks(PEAKS)
        targets = record(panel.target_peak_changed)

        panel.target_peak_combo.setCurrentIndex(1)

        assert targets == [(3,)] and panel.get_selected_target_peak_id() == 3

    def test_an_invalid_or_data_less_target_is_ignored(self, panel):
        targets = record(panel.target_peak_changed)

        panel._target_peak_changed(-1)
        panel.target_peak_combo.addItem("no data")

        assert targets == [] and panel.get_selected_target_peak_id() is None

    def test_keeping_or_rejecting_a_peak_is_announced(self, panel):
        panel.set_detected_peaks(PEAKS)
        approvals = record(panel.peak_approval_changed)

        panel.peak_table.cellWidget(1, 0).setChecked(True)
        panel.peak_table.cellWidget(0, 0).setChecked(False)

        assert approvals == [(2, True), (1, False)]
        assert all(isinstance(panel.peak_table.cellWidget(r, 0), QCheckBox) for r in range(3))

    def test_a_remove_button_names_its_peak(self, panel):
        panel.set_detected_peaks(PEAKS)
        removed = record(panel.peak_remove_requested)

        panel.peak_table.cellWidget(2, 4).click()
        panel.peak_table.cellWidget(0, 4).click()

        assert removed == [(3,), (1,)]
