# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D deconvolution window, fifth part: image and CSV export, clearing, accepting and the comparison table copy."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QMessageBox, QTableWidget, QTableWidgetItem, QTableWidgetSelectionRange

from spectramap.gui import one_d_deconvolution_window as module
from spectramap.gui.one_d_deconvolution_window import OneDDeconvolutionWindow

pytestmark = pytest.mark.gui

X_LABEL = "Raman shift (cm-1)"
Y_LABEL = "Intensity (a.u.)"

PNG = "PNG Image (*.png)"
JPEG = "JPEG Image (*.jpg *.jpeg)"
TIFF = "TIFF Image (*.tif *.tiff)"
PDF = "PDF Document (*.pdf)"
SVG = "SVG Vector Image (*.svg)"


def build(qtbot):
    window = OneDDeconvolutionWindow(np.linspace(100.0, 200.0, 11), np.linspace(0.0, 10.0, 11), X_LABEL, Y_LABEL, "ROI: 100 to 200")
    qtbot.addWidget(window)

    return window


@pytest.fixture
def window(qtbot):
    return build(qtbot)


def spy(monkeypatch, target, name):
    calls = []
    monkeypatch.setattr(target, name, lambda *a, **k: calls.append((a, k)))

    return calls


@pytest.fixture
def boxes(monkeypatch):
    shown = []

    class FakeBox:
        StandardButton = QMessageBox.StandardButton

        @staticmethod
        def critical(*args):
            shown.append(("critical", args))

        @staticmethod
        def warning(*args):
            shown.append(("warning", args))

        @staticmethod
        def information(*args):
            shown.append(("information", args))

    monkeypatch.setattr(module, "QMessageBox", FakeBox)

    return shown


@pytest.fixture
def dialog(monkeypatch):
    state = SimpleNamespace(calls=[], result=("", ""))

    class FakeFileDialog:
        @staticmethod
        def getSaveFileName(*args):
            state.calls.append(args)

            return state.result

    monkeypatch.setattr(module, "QFileDialog", FakeFileDialog)

    return state


class TestImageExport:
    @pytest.fixture
    def saving(self, window, boxes, dialog, monkeypatch):
        window.boxes, window.dialog, window.saved = boxes, dialog, []
        window.current_fit_result = object()
        monkeypatch.setattr(window.figure, "savefig", lambda *args, **kwargs: window.saved.append((args, kwargs)))

        return window

    @pytest.mark.parametrize("selected, extension", [(PNG, ".png"), (JPEG, ".jpg"), (TIFF, ".tiff"), (PDF, ".pdf"), (SVG, ".svg"), ("Something else", ".png"), ("", ".png")])
    def test_a_name_without_an_extension_gets_one_from_the_filter(self, saving, selected, extension):
        saving.dialog.result = ("C:/out/preview", selected)

        saving._export_preview_image()

        assert saving.saved[0][0] == ("C:/out/preview" + extension,)

    def test_a_typed_extension_is_kept(self, saving):
        saving.dialog.result = ("C:/out/preview.pdf", PNG)

        saving._export_preview_image()

        assert saving.saved[0][0] == ("C:/out/preview.pdf",)

    def test_the_figure_is_saved_at_the_chosen_resolution(self, saving):
        saving.export_dpi_spin.setValue(600)
        saving.dialog.result = ("C:/out/preview.png", PNG)

        saving._export_preview_image()

        assert saving.saved == [(("C:/out/preview.png",), {"dpi": 600, "bbox_inches": "tight"})]
        assert saving.boxes == [("information", (saving, "Image Exported", "The customized preview was exported at 600 DPI."))]

    def test_cancelling_the_dialog_saves_nothing(self, saving):
        saving._export_preview_image()

        assert saving.saved == [] and saving.boxes == []

    def test_a_failed_save_is_reported(self, saving, monkeypatch):
        def broken(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(saving.figure, "savefig", broken)
        saving.dialog.result = ("C:/out/preview.png", PNG)

        saving._export_preview_image()

        assert saving.boxes == [("critical", (saving, "Image Export Failed", "disk full"))]

    def test_a_real_image_is_written(self, saving, monkeypatch, tmp_path):
        monkeypatch.undo()
        monkeypatch.setattr(module, "QMessageBox", SimpleNamespace(information=lambda *a: None, critical=lambda *a: None, warning=lambda *a: None))
        monkeypatch.setattr(module, "QFileDialog", SimpleNamespace(getSaveFileName=lambda *a: (str(tmp_path / "preview"), PNG)))
        saving.export_dpi_spin.setValue(100)

        saving._export_preview_image()

        assert (tmp_path / "preview.png").stat().st_size > 0


def fit_result(**changes):
    peaks = [
        SimpleNamespace(peak_number=1, center=130.0, center_error=0.1, height=5.0, height_error=0.2, fwhm=10.0, fwhm_error=0.3, area=50.0, area_error=1.0,
                        mixing=None, mixing_error=None, polarity=1),
        SimpleNamespace(peak_number=2, center=170.0, center_error=0.1, height=4.0, height_error=0.2, fwhm=8.0, fwhm_error=0.3, area=30.0, area_error=1.0,
                        mixing=0.5, mixing_error=0.05, polarity=-1),
    ]
    y = np.linspace(0.0, 10.0, 11)
    values = dict(
        model_name="Gaussian", peak_direction="Positive only", fit_status="success", r_squared=0.99, rss=1.5, normalized_rss=0.1, rmse=0.2,
        reduced_chi_squared=1.1, aic=10.0, aicc=11.0, bic=12.0, adjusted_r_squared=0.98, selection_status="valid", valid_peak_count=2, warnings=["w1", "w2"],
        peak_results=peaks, component_curves=[y * 0.4, y * 0.5], total_fitted_curve=y * 0.9, baseline_curve=np.full(11, 0.5), residual=y * 0.1,
    )
    values.update(changes)

    return SimpleNamespace(**values)


class TestCsvExport:
    @pytest.fixture
    def exporting(self, window, boxes, dialog, monkeypatch, tmp_path):
        monkeypatch.setattr(module, "_csv_value", str)
        monkeypatch.setattr(module, "_seed_text", lambda seed: str(seed["center"]))
        window.boxes, window.dialog, window.path = boxes, dialog, tmp_path / "fit.csv"
        window.current_fit_result = fit_result()
        window.recommended_peak_count = 3
        window.fit_settings_used = {"mode": "Manual Peak Count", "baseline": "Constant", "seeding": "Manual", "seeds": [{"center": 130.0}, {"center": 170.0}]}
        dialog.result = (str(window.path), "CSV Files (*.csv)")

        return window

    def lines(self, window):
        text = window.path.read_text(encoding="utf-8")
        parts = text.split("\n")
        blank = parts.index("")

        return parts[:blank], parts[blank + 1:-1]

    def test_exporting_needs_a_fit(self, exporting):
        exporting.current_fit_result = None

        exporting._export_fit_csv()

        assert exporting.boxes == [("warning", (exporting, "No Fit Available", "Run deconvolution before exporting."))] and exporting.dialog.calls == []

    def test_the_dialog_proposes_a_csv_name(self, exporting):
        exporting._export_fit_csv()

        assert exporting.dialog.calls == [(exporting, "Export Deconvolution CSV", "deconvolution_fit.csv", "CSV Files (*.csv)")]

    def test_cancelling_writes_nothing(self, exporting):
        exporting.dialog.result = ("", "")

        exporting._export_fit_csv()

        assert not exporting.path.exists() and exporting.boxes == []

    def test_the_metadata_block(self, exporting):
        exporting._export_fit_csv()

        meta, _ = self.lines(exporting)

        assert meta == [
            "# ROI Deconvolution Export", "# Model,Gaussian", "# Peak direction,Positive only", "# Mode,Manual Peak Count", "# Baseline,Constant", "# Seeding,Manual",
            "# Seed P1,130.0", "# Seed P2,170.0", "# ROI,ROI: 100 to 200", f"# X label,{X_LABEL}", f"# Y label,{Y_LABEL}", "# Fit status,success", "# R squared,0.99",
            "# RSS,1.5", "# Normalized RSS,0.1", "# RMSE,0.2", "# Reduced chi squared,1.1", "# AIC,10.0", "# AICc,11.0", "# BIC,12.0", "# Adjusted R squared,0.98",
            "# Recommended peak count,3", "# Selection status,valid", "# Valid peak count,2", "# Warnings,w1 | w2", "# Peak properties",
            "# Peak,Center,Center Error,Height,Height Error,FWHM,FWHM Error,Area,Area Error,Mixing,Mixing Error,Polarity",
            "# P1,130.0,0.1,5.0,0.2,10.0,0.3,50.0,1.0,,,1", "# P2,170.0,0.1,4.0,0.2,8.0,0.3,30.0,1.0,0.5,0.05,-1",
        ]

    def test_the_curves_follow_the_metadata(self, exporting):
        exporting._export_fit_csv()

        _, table = self.lines(exporting)
        x, y = exporting.x_values, exporting.y_values
        result = exporting.current_fit_result

        assert table[0] == f"{X_LABEL},Original Data,Total Fit,Baseline,Residual,Peak 1,Peak 2" and len(table) == 12
        expected = [x[3], y[3], result.total_fitted_curve[3], result.baseline_curve[3], result.residual[3], result.component_curves[0][3], result.component_curves[1][3]]
        assert table[4] == ",".join(str(value) for value in expected)

    def test_missing_curves_are_written_as_nan(self, exporting):
        exporting.current_fit_result = fit_result(total_fitted_curve=None, baseline_curve=None, residual=None, component_curves=None)

        exporting._export_fit_csv()

        _, table = self.lines(exporting)
        assert table[0] == f"{X_LABEL},Original Data,Total Fit,Baseline,Residual" and table[1] == f"{exporting.x_values[0]},{exporting.y_values[0]},nan,nan,nan"

    def test_an_empty_x_label_is_called_x(self, exporting):
        exporting.x_label = ""

        exporting._export_fit_csv()

        assert self.lines(exporting)[1][0].startswith("X,Original Data")

    def test_without_recorded_settings_the_fields_are_blank(self, exporting):
        del exporting.fit_settings_used

        exporting._export_fit_csv()

        meta, _ = self.lines(exporting)
        assert "# Mode," in meta and "# Baseline," in meta and "# Seeding," in meta and not any(line.startswith("# Seed P") for line in meta)

    def test_a_missing_extension_is_added(self, exporting, tmp_path):
        exporting.dialog.result = (str(tmp_path / "plain"), "CSV Files (*.csv)")

        exporting._export_fit_csv()

        assert (tmp_path / "plain.csv").exists()

    def test_an_upper_case_extension_is_accepted(self, exporting, tmp_path):
        exporting.dialog.result = (str(tmp_path / "plain.CSV"), "CSV Files (*.csv)")

        exporting._export_fit_csv()

        assert (tmp_path / "plain.CSV").exists() and not (tmp_path / "plain.CSV.csv").exists()

    def test_success_is_announced(self, exporting):
        exporting._export_fit_csv()

        assert exporting.boxes == [("information", (exporting, "CSV Exported", "Fit metadata and fitted curve data were exported."))]

    def test_a_failed_write_is_reported(self, exporting, tmp_path):
        exporting.dialog.result = (str(tmp_path / "missing_folder" / "fit.csv"), "CSV Files (*.csv)")

        exporting._export_fit_csv()

        assert len(exporting.boxes) == 1 and exporting.boxes[0][0] == "critical" and exporting.boxes[0][1][1] == "CSV Export Failed" and exporting.boxes[0][1][2]


class TestClearing:
    def test_clearing_resets_the_results_and_the_display(self, window, monkeypatch):
        draws = spy(monkeypatch, window, "_draw_plot")
        window.current_fit_result, window.auto_results, window.recommended_peak_count, window.selection_note = object(), {1: object()}, 2, "note"
        window.accept_button.setEnabled(True)
        window.clear_button.setEnabled(True)
        window.peak_results_label.setPlainText("old")
        window.comparison_table.setRowCount(3)
        window.recommendation_label.setPlainText("old")
        window.diagnostics_label.setPlainText("old")

        window.clear_deconvolution()

        assert window.current_fit_result is None and window.auto_results == {} and window.recommended_peak_count is None and window.selection_note == ""
        assert not window.accept_button.isEnabled() and not window.clear_button.isEnabled() and window.comparison_table.rowCount() == 0
        assert window.peak_results_label.toPlainText() == "Run deconvolution to view peak parameters."
        assert window.recommendation_label.toPlainText() == "Auto mode compares 1\u20135 peak models using BIC, AIC, and reduced \u03c7\u00b2."
        assert window.diagnostics_label.toPlainText() == "Warnings and fit diagnostics appear here." and window.status_label.text() == "Deconvolution cleared."
        assert len(draws) == 1

    def test_the_clear_button_clears(self, window, monkeypatch):
        draws = spy(monkeypatch, window, "_draw_plot")
        window.clear_button.setEnabled(True)

        window.clear_button.click()

        assert window.status_label.text() == "Deconvolution cleared." and len(draws) == 1


class TestAccepting:
    def result(self):
        return SimpleNamespace(peak_results=[1, 2, 3])

    def test_nothing_is_accepted_without_a_fit(self, window):
        received = []
        window.fit_accepted.connect(received.append)

        window.accept_current_fit()

        assert received == [] and not window.status_label.text().startswith("Fit accepted")

    def test_the_accepted_fit_is_sent_with_its_settings(self, window):
        received = []
        window.fit_accepted.connect(received.append)
        window.current_fit_result = self.result()
        window.model_combo.setCurrentText("Gaussian")
        window.baseline_combo.setCurrentText("Linear")
        window.recommended_peak_count = 3

        window.accept_current_fit()

        payload = received[0]
        assert set(payload) == {"fit_result", "model_name", "baseline_mode", "peak_count", "mode", "recommended_peak_count"}
        assert (payload["model_name"], payload["baseline_mode"], payload["peak_count"], payload["mode"], payload["recommended_peak_count"]) == (
            "Gaussian", "Linear", 3, window.mode_combo.currentText(), 3)
        assert window.status_label.text() == "Fit accepted in the main plotter."

    def test_the_payload_is_a_copy(self, window):
        received = []
        window.fit_accepted.connect(received.append)
        window.current_fit_result = self.result()

        window.accept_current_fit()
        window.current_fit_result.peak_results.append(4)

        assert received[0]["fit_result"] is not window.current_fit_result and received[0]["fit_result"].peak_results == [1, 2, 3]

    def test_the_accept_button_accepts(self, window):
        received = []
        window.fit_accepted.connect(received.append)
        window.current_fit_result = self.result()
        window.accept_button.setEnabled(True)

        window.accept_button.click()

        assert len(received) == 1


def fill_table(window, rows=3):
    table = window.comparison_table
    table.setRowCount(rows)

    for row in range(rows):
        for column in range(table.columnCount()):
            table.setItem(row, column, QTableWidgetItem(f"r{row}c{column}"))

    return table


def key_event(key, modifiers=Qt.KeyboardModifier.NoModifier):
    return QKeyEvent(QEvent.Type.KeyPress, key, modifiers)


class TestTableCopy:
    def test_control_c_copies_instead_of_the_default_handling(self, window, monkeypatch):
        copies = spy(monkeypatch, window, "_copy_comparison_table")
        defaults = []
        monkeypatch.setattr(QTableWidget, "keyPressEvent", lambda table, event: defaults.append(event))

        window._comparison_table_key_press(key_event(Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier))

        assert len(copies) == 1 and defaults == []

    @pytest.mark.parametrize("key, modifiers", [(Qt.Key.Key_C, Qt.KeyboardModifier.NoModifier), (Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier), (Qt.Key.Key_Down, Qt.KeyboardModifier.NoModifier)])
    def test_other_keys_use_the_default_handling(self, window, monkeypatch, key, modifiers):
        copies = spy(monkeypatch, window, "_copy_comparison_table")
        defaults = []
        monkeypatch.setattr(QTableWidget, "keyPressEvent", lambda table, event: defaults.append((table, event)))
        event = key_event(key, modifiers)

        window._comparison_table_key_press(event)

        assert copies == [] and defaults == [(window.comparison_table, event)]

    def test_the_selected_block_is_copied_with_its_headers(self, window):
        table = fill_table(window)
        table.setRangeSelected(QTableWidgetSelectionRange(0, 1, 1, 2), True)

        window._copy_comparison_table()

        assert QApplication.clipboard().text() == "Status\tR\u00b2\nr0c1\tr0c2\nr1c1\tr1c2"

    def test_an_empty_cell_is_copied_as_blank(self, window):
        table = fill_table(window)
        table.setItem(1, 2, None)
        table.setRangeSelected(QTableWidgetSelectionRange(0, 1, 1, 2), True)

        window._copy_comparison_table()

        assert QApplication.clipboard().text() == "Status\tR\u00b2\nr0c1\tr0c2\nr1c1\t"

    def test_without_a_selection_the_clipboard_is_untouched(self, window):
        fill_table(window)
        QApplication.clipboard().setText("sentinel")

        window._copy_comparison_table()

        assert QApplication.clipboard().text() == "sentinel"

    def test_the_keyboard_shortcut_reaches_the_copy(self, window, qtbot):
        table = fill_table(window)
        window.show()
        table.setRangeSelected(QTableWidgetSelectionRange(0, 0, 0, 1), True)
        table.setFocus()
        QApplication.clipboard().setText("sentinel")

        qtbot.keyClick(table, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)

        assert QApplication.clipboard().text() == "Peaks\tStatus\nr0c0\tr0c1"


class TestCandidateStatus:
    def candidate(self, status="valid"):
        return SimpleNamespace(selection_status=status, weak_peak_count=1, boundary_peak_count=2, narrow_peak_count=3, broad_peak_count=4)

    def test_an_accepted_decision(self):
        decision = SimpleNamespace(accepted=True, reason="BIC improved")

        assert OneDDeconvolutionWindow._candidate_status_text(self.candidate(), decision) == "Accepted: BIC improved"

    def test_a_rejected_decision(self):
        decision = SimpleNamespace(accepted=False, reason="peaks overlap")

        assert OneDDeconvolutionWindow._candidate_status_text(self.candidate(), decision) == "Rejected: peaks overlap"

    def test_a_valid_candidate_without_a_decision(self):
        assert OneDDeconvolutionWindow._candidate_status_text(self.candidate(), None) == "Valid"

    def test_an_excluded_candidate_lists_its_problems(self):
        assert OneDDeconvolutionWindow._candidate_status_text(self.candidate("invalid"), None) == "Excluded: 1 weak, 2 edge, 3 narrow, 4 broad"

    def test_a_decision_wins_over_the_validity(self):
        decision = SimpleNamespace(accepted=True, reason="ok")

        assert OneDDeconvolutionWindow._candidate_status_text(self.candidate("invalid"), decision) == "Accepted: ok"
