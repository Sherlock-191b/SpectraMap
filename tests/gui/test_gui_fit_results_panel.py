"""The table of fitted peaks, the statistics table and the copy / clear actions."""

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QTableWidget

from spectramap.core.one_d_data_models import OneDPeakFitResult, OneDPeakResult
from spectramap.gui.one_d_fit_results_panel import OneDFitResultsPanel

pytestmark = pytest.mark.gui


@pytest.fixture
def panel(qtbot):
    widget = OneDFitResultsPanel()
    qtbot.addWidget(widget)
    return widget


def result(**overrides):
    values = dict(
        model_name="Gaussian",
        peak_results=[
            OneDPeakResult(
                peak_number=1, center=40.0, height=5.0, fwhm=8.0, area=42.5,
                center_error=0.1, height_error=0.2, fwhm_error=None,
            ),
            OneDPeakResult(peak_number=2, center=np.nan, height=1.23456789012, fwhm=2.0, area=None),
        ],
        fit_status="good",
        r_squared=0.99,
        rss=1.5,
        rmse=None,
        reduced_chi_squared=1.1,
        aic=-10.0,
        bic=-8.0,
        parameter_count=6,
        degrees_of_freedom=95,
    )
    values.update(overrides)
    return OneDPeakFitResult(**values)


def cell(table, row, column):
    return table.item(row, column).text()


class TestDisplayValue:
    @pytest.mark.parametrize("value, expected", [
        (None, "Unavailable"),
        (np.nan, "Unavailable"),
        (np.inf, "Unavailable"),
        (1.23456789012, "1.2345679"),
        (100.0, "100"),
        (3, "3"),
        ("good", "good"),
        (np.float32(1.5), "1.5"),
    ])
    def test_readable_text(self, value, expected):
        assert OneDFitResultsPanel._display_value(value) == expected


class TestLayout:
    def test_empty_state(self, panel):
        assert panel.status_label.text() == "No fit has been performed."
        assert panel.warnings_label.text() == "No warnings."
        assert panel.parameter_table.rowCount() == 0 and panel.statistics_table.rowCount() == 0

    def test_tables_are_read_only_with_the_expected_headers(self, panel):
        headers = [panel.parameter_table.horizontalHeaderItem(i).text() for i in range(8)]

        assert headers == ["Peak", "Center", "Height", "FWHM", "Area", "Center Error", "Height Error", "FWHM Error"]
        assert [panel.statistics_table.horizontalHeaderItem(i).text() for i in range(2)] == ["Statistic", "Value"]
        assert panel.parameter_table.editTriggers() == QTableWidget.EditTrigger.NoEditTriggers
        assert panel.statistics_table.editTriggers() == QTableWidget.EditTrigger.NoEditTriggers


class TestShowFitResult:
    def test_the_status_and_peak_rows(self, panel):
        panel.show_fit_result(result())

        table = panel.parameter_table

        assert panel.status_label.text() == "Fit status: good"
        assert table.rowCount() == 2
        assert [cell(table, 0, c) for c in range(8)] == ["1", "40", "5", "8", "42.5", "0.1", "0.2", "Unavailable"]
        assert [cell(table, 1, c) for c in range(8)] == [
            "2", "Unavailable", "1.2345679", "2", "Unavailable", "Unavailable", "Unavailable", "Unavailable",
        ]

    def test_the_statistics_table(self, panel):
        panel.show_fit_result(result())

        table = panel.statistics_table
        rows = [(cell(table, r, 0), cell(table, r, 1)) for r in range(table.rowCount())]

        assert rows == [
            ("Fit model", "Gaussian"),
            ("Fit status", "good"),
            ("R\u00b2", "0.99"),
            ("RSS", "1.5"),
            ("RMSE", "Unavailable"),
            ("Reduced chi\u00b2", "1.1"),
            ("AIC", "-10"),
            ("BIC", "-8"),
            ("Parameter count", "6"),
            ("Degrees of freedom", "95"),
        ]

    def test_warnings_and_the_error_message_are_listed(self, panel):
        panel.show_fit_result(result(warnings=["first", "second"], error_message="failed badly"))

        assert panel.warnings_label.text() == "\u2022 first<br>\u2022 second<br>\u2022 failed badly"

    def test_no_warnings_message(self, panel):
        panel.show_fit_result(result())

        assert panel.warnings_label.text() == "No warnings."

    def test_a_new_result_replaces_the_previous_rows(self, panel):
        panel.show_fit_result(result())

        panel.show_fit_result(result(peak_results=[OneDPeakResult(peak_number=1, center=1.0)]))

        assert panel.parameter_table.rowCount() == 1

    def test_none_clears_everything(self, panel):
        panel.show_fit_result(result(warnings=["w"]))

        panel.show_fit_result(None)

        assert panel.status_label.text() == "No fit has been performed."
        assert panel.parameter_table.rowCount() == 0 and panel.statistics_table.rowCount() == 0
        assert panel.warnings_label.text() == "No warnings."

    def test_the_clear_button_clears(self, panel):
        panel.show_fit_result(result())

        panel.clear_button.click()

        assert panel.parameter_table.rowCount() == 0


class TestCopyResults:
    def test_the_clipboard_receives_tab_separated_tables_and_warnings(self, panel):
        panel.show_fit_result(result(warnings=["careful"]))

        panel.copy_button.click()

        text = QApplication.clipboard().text()
        lines = text.split("\n")

        assert lines[0] == "Peak Parameters"
        assert lines[1] == "Peak\tCenter\tHeight\tFWHM\tArea\tCenter Error\tHeight Error\tFWHM Error"
        assert lines[2] == "1\t40\t5\t8\t42.5\t0.1\t0.2\tUnavailable"
        assert "" in lines and "Fit Statistics" in lines
        assert "Fit model\tGaussian" in lines and "Degrees of freedom\t95" in lines
        assert lines[-2:] == ["Warnings and Diagnostics", "\u2022 careful"]

    def test_copying_an_empty_panel_gives_just_the_headers(self, panel):
        panel.copy_results()

        assert QApplication.clipboard().text().split("\n")[:2] == [
            "Peak Parameters",
            "Peak\tCenter\tHeight\tFWHM\tArea\tCenter Error\tHeight Error\tFWHM Error",
        ]
