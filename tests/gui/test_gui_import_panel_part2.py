# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 2D import panel, second half: calibration, header text, file choosing, validation and button state."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from spectramap.core.constants import FITTING_MODELS
from spectramap.gui import import_panel as module
from spectramap.gui.import_panel import ImportPanel

pytestmark = pytest.mark.gui

RANGE_METHOD = "Known reference within a range"


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))

    return received


class FakeFileDialog:
    folder = ""
    path = ""
    calls = []

    @staticmethod
    def getExistingDirectory(parent, title):
        FakeFileDialog.calls.append(("folder", parent, title))

        return FakeFileDialog.folder

    @staticmethod
    def getOpenFileName(parent, title):
        FakeFileDialog.calls.append(("file", parent, title))

        return FakeFileDialog.path, ""


@pytest.fixture
def dialog(monkeypatch):
    FakeFileDialog.folder, FakeFileDialog.path, FakeFileDialog.calls = "", "", []
    monkeypatch.setattr(module, "QFileDialog", FakeFileDialog)

    return FakeFileDialog


@pytest.fixture
def panel(qtbot):
    widget = ImportPanel()
    qtbot.addWidget(widget)

    return widget


def report(valid=True, items=()):
    return SimpleNamespace(is_valid=valid, items=[SimpleNamespace(valid=ok, message=text) for ok, text in items])


def make_ready(panel, tmp_path):
    panel.file_paths = {role: tmp_path / f"{role}.txt" for role in ("header", "x", "y")}
    panel.update_validation_summary(report(True, [(True, "All good")]))


FIELDS = (
    "reference_minimum_label", "reference_minimum_spin", "reference_maximum_label", "reference_maximum_spin",
    "known_reference_label", "known_reference_value",
)


class TestCalibration:
    def test_enabling_calibration_enables_the_method_and_the_buttons(self, panel):
        panel.enable_calibration_controls(True)

        assert panel.calibration_method_combo.isEnabled()
        assert panel.calibration_apply_button.isEnabled() and panel.calibration_clear_button.isEnabled()
        assert all(getattr(panel, name).isHidden() for name in FIELDS)

    def test_the_range_fields_appear_only_for_range_calibration(self, panel):
        panel.enable_calibration_controls(True)

        panel.calibration_method_combo.setCurrentText(RANGE_METHOD)

        assert all(not getattr(panel, name).isHidden() and getattr(panel, name).isEnabled() for name in FIELDS)

        panel.calibration_method_combo.setCurrentText("Rayleigh zero-reference")

        assert all(getattr(panel, name).isHidden() and not getattr(panel, name).isEnabled() for name in FIELDS)

    def test_range_fields_stay_hidden_while_calibration_is_disabled(self, panel):
        panel.calibration_method_combo.setCurrentText(RANGE_METHOD)

        assert all(getattr(panel, name).isHidden() for name in FIELDS)

        panel.enable_calibration_controls(True)

        assert all(not getattr(panel, name).isHidden() for name in FIELDS)

        panel.enable_calibration_controls(False)

        assert all(getattr(panel, name).isHidden() for name in FIELDS) and not panel.calibration_apply_button.isEnabled()

    def test_a_method_change_is_announced(self, panel):
        received = record(panel.calibration_method_changed)

        panel.calibration_method_combo.setCurrentText("Rayleigh zero-reference")

        assert received == [("Rayleigh zero-reference",)]

    def test_the_reference_range_is_announced_in_increasing_order(self, panel):
        received = record(panel.reference_range_changed)

        panel.reference_minimum_spin.setValue(5.0)
        panel.reference_maximum_spin.setValue(10.0)

        assert received == [(0.0, 5.0), (5.0, 10.0)]

    def test_the_known_position_is_announced_as_a_float(self, panel):
        received = record(panel.known_reference_value_changed)

        panel.known_reference_value.setValue(520.5)

        assert received == [(520.5,)] and isinstance(received[0][0], float)

    def test_the_settings_can_be_read_back(self, panel):
        panel.calibration_method_combo.setCurrentText(RANGE_METHOD)
        panel.reference_minimum_spin.setValue(300.0)
        panel.reference_maximum_spin.setValue(200.0)
        panel.known_reference_value.setValue(250.5)

        assert panel.get_selected_calibration_method() == RANGE_METHOD
        assert panel.get_reference_range() == (200.0, 300.0)
        assert panel.get_known_reference_position() == 250.5
        assert panel.get_calibration_settings() == {
            "method": RANGE_METHOD, "reference_minimum": 300.0, "reference_maximum": 200.0, "known_reference_position": 250.5,
        }

    def test_there_is_no_reference_peak_any_more(self, panel):
        assert panel.get_selected_reference_peak_id() is None

    def test_reference_candidates_fill_the_target_list(self, panel):
        peaks = [SimpleNamespace(peak_id=4, x_position=520.0, y_position=9.0, approved=True)]

        panel.set_reference_peak_candidates(peaks)

        assert panel.peak_table.rowCount() == 1 and panel.get_selected_target_peak_id() == 4


class TestHeaderAndMode:
    def test_the_header_is_listed_line_by_line(self, panel):
        unit = "\u00b5m"
        metadata = SimpleNamespace(
            size_x=3, size_y=2, size_graph=1024, scan_width=30.0, scan_height=20.5, scan_unit=unit, scan_origin_x=0.0,
            scan_origin_y=1.5, scan_origin_z=-2.0, x_axis_unit="cm-1", data_unit="counts",
        )

        panel.set_header_information(metadata)

        assert panel.header_information_label.text() == (
            "Spatial size: 3 \u00d7 2 pixels<br>Spectral points: 1024<br>"
            f"Scan width: 30 {unit}<br>Scan height: 20.5 {unit}<br>"
            "Scan origin X: 0<br>Scan origin Y: 1.5<br>Scan origin Z: -2<br>Spectral unit: cm-1<br>Intensity unit: counts"
        )

    def test_a_grid_click_selects_the_pixel_mode_silently(self, panel):
        received = record(panel.representative_mode_changed)

        panel.set_selected_pixel_mode()

        assert panel.representative_mode_combo.currentText() == "Selected pixel" and received == []

    def test_the_workflow_message_can_be_changed(self, panel):
        panel.set_workflow_status("Fitting...")

        assert panel.workflow_status_label.text() == "Fitting..."

    def test_the_chosen_model_and_baseline_are_available(self, panel):
        assert panel.get_selected_fit_model() == FITTING_MODELS[0]
        assert panel.get_selected_baseline_type() == "Constant"

        panel.model_combo.setCurrentText(FITTING_MODELS[1])
        panel.baseline_combo.setCurrentText("Linear")

        assert panel.get_selected_fit_model() == FITTING_MODELS[1] and panel.get_selected_baseline_type() == "Linear"


class TestFileChoosing:
    def test_the_chosen_folder_is_announced(self, panel, dialog):
        dialog.folder = "C:/data/run1"
        received = record(panel.auto_detection_requested)

        panel.start_auto_detection()

        assert received == [("C:/data/run1",)] and dialog.calls == [("folder", panel, "Select data folder")]

    def test_cancelling_the_folder_dialog_announces_nothing(self, panel, dialog):
        received = record(panel.auto_detection_requested)

        panel.start_auto_detection()

        assert received == []

    @pytest.mark.parametrize("role, method", [("header", "choose_header_file"), ("x", "choose_x_file"), ("y", "choose_y_file")])
    def test_a_chosen_file_is_stored_and_announced(self, panel, dialog, tmp_path, role, method):
        dialog.path = str(tmp_path / "data.txt")
        received = record(panel.files_changed)

        chosen = getattr(panel, method)()

        assert chosen == Path(dialog.path) and panel.file_paths[role] == Path(dialog.path) and received == [()]
        assert panel.file_status_labels[role].text() == f"Reading: {dialog.path}"
        assert dialog.calls == [("file", panel, f"Choose {role} file")]

    def test_cancelling_the_file_dialog_changes_nothing(self, panel, dialog):
        received = record(panel.files_changed)

        assert panel.choose_header_file() is None

        assert received == [] and panel.file_status_labels["header"].text() == "Not selected"


class TestFileStatus:
    @pytest.mark.parametrize("status", ["Valid", "Invalid", "Warning"])
    def test_known_statuses_get_a_symbol(self, panel, status):
        panel.update_file_status("x", status, "detail")

        text = panel.file_status_labels["x"].text()
        assert not text[0].isascii() and text.endswith(f"{status}: detail")

    def test_other_statuses_have_no_symbol(self, panel):
        panel.update_file_status("y", "Reading", "file.txt")

        assert panel.file_status_labels["y"].text() == "Reading: file.txt"

    def test_without_a_message_only_the_status_is_shown(self, panel):
        panel.update_file_status("header", "Reading")

        assert panel.file_status_labels["header"].text() == "Reading"

    def test_an_unknown_file_role_is_rejected(self, panel):
        with pytest.raises(KeyError, match="Unknown file role: z"):
            panel.update_file_status("z", "Valid")


class TestValidation:
    def test_the_results_are_listed_with_check_marks(self, panel):
        panel.update_validation_summary(report(False, [(True, "Header ok"), (False, "X file missing")]))

        first, second = panel.validation_label.text().split("<br>")
        assert first.endswith(" Header ok") and second.endswith(" X file missing") and first[0] != second[0]
        assert panel._validation_is_valid is False

    def test_an_empty_report_says_so(self, panel):
        panel.update_validation_summary(report(True))

        assert panel.validation_label.text() == "No validation results" and panel._validation_is_valid is True


class TestButtonState:
    def test_a_complete_valid_dataset_enables_both_actions(self, panel, tmp_path):
        make_ready(panel, tmp_path)

        assert panel.generate_button.isEnabled() and panel.deconvolution_button.isEnabled()

    def test_a_missing_file_disables_both_actions(self, panel, tmp_path):
        make_ready(panel, tmp_path)

        panel.file_paths["y"] = None
        panel.update_generate_button_state()

        assert not panel.generate_button.isEnabled() and not panel.deconvolution_button.isEnabled()

    def test_an_invalid_dataset_disables_both_actions(self, panel, tmp_path):
        make_ready(panel, tmp_path)

        panel.update_validation_summary(report(False, [(False, "Bad header")]))

        assert not panel.generate_button.isEnabled() and not panel.deconvolution_button.isEnabled()

    def test_without_a_model_only_deconvolution_stays_available(self, panel, tmp_path):
        make_ready(panel, tmp_path)

        panel.model_combo.clear()

        assert not panel.generate_button.isEnabled() and panel.deconvolution_button.isEnabled()

    def test_changing_the_model_or_baseline_keeps_a_ready_dataset_ready(self, panel, tmp_path):
        make_ready(panel, tmp_path)

        panel.model_combo.setCurrentText(FITTING_MODELS[1])
        panel.baseline_combo.setCurrentText("Linear")

        assert panel.generate_button.isEnabled()

    def test_a_file_status_update_refreshes_the_buttons(self, panel, tmp_path):
        make_ready(panel, tmp_path)
        panel.generate_button.setEnabled(False)

        panel.update_file_status("x", "Valid")

        assert panel.generate_button.isEnabled()


class TestManualImport:
    def test_starting_a_manual_import_resets_everything(self, panel, tmp_path):
        make_ready(panel, tmp_path)
        panel.update_file_status("x", "Valid", "ok")
        panel.header_information_label.setText("old header")
        panel.enable_roi_controls(0, 10)
        panel.enable_peak_detection(True)
        panel.set_detected_peaks([SimpleNamespace(peak_id=1, x_position=1.0, y_position=1.0, approved=True)])
        panel.enable_calibration_controls(True)

        panel.start_manual_import()

        assert panel.file_paths == {"header": None, "x": None, "y": None} and panel._validation_is_valid is False
        assert all(label.text() == "Not selected" for label in panel.file_status_labels.values())
        assert panel.validation_label.text() == "Select header, X-axis, and Y-data files"
        assert panel.header_information_label.text() == "No dataset loaded"
        assert not panel.roi_start_spin.isEnabled() and not panel.roi_end_spin.isEnabled() and not panel.detect_peaks_button.isEnabled()
        assert panel.peak_table.rowCount() == 0 and not panel.target_peak_combo.isEnabled()
        assert not panel.calibration_method_combo.isEnabled() and not panel.calibration_apply_button.isEnabled()
        assert not panel.generate_button.isEnabled() and not panel.deconvolution_button.isEnabled()
