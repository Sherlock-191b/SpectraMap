import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.one_d_data_models import (
    OneDPeakFitResult,
    OneDPeakResult,
)


class OneDFitResultsPanel(QWidget):
    """Show fitted peak parameters, fit statistics, and warnings."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self._create_ui()

    def _create_ui(self):
        """Create parameter, statistics, warning, and copy sections."""
        layout = QVBoxLayout(
            self
        )

        layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        self.status_label = QLabel(
            "No fit has been performed."
        )

        self.status_label.setWordWrap(
            True
        )

        parameter_group = QGroupBox(
            "Peak Parameters"
        )

        parameter_layout = QVBoxLayout(
            parameter_group
        )

        self.parameter_table = QTableWidget(
            0,
            8,
        )

        self.parameter_table.setHorizontalHeaderLabels(
            [
                "Peak",
                "Center",
                "Height",
                "FWHM",
                "Area",
                "Center Error",
                "Height Error",
                "FWHM Error",
            ]
        )

        self.parameter_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectItems
        )

        self.parameter_table.setSelectionMode(
            QTableWidget.SelectionMode.ExtendedSelection
        )

        self.parameter_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.parameter_table.horizontalHeader().setStretchLastSection(
            True
        )

        parameter_layout.addWidget(
            self.parameter_table
        )

        statistics_group = QGroupBox(
            "Fit Statistics"
        )

        statistics_layout = QVBoxLayout(
            statistics_group
        )

        self.statistics_table = QTableWidget(
            0,
            2,
        )

        self.statistics_table.setHorizontalHeaderLabels(
            [
                "Statistic",
                "Value",
            ]
        )

        self.statistics_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectItems
        )

        self.statistics_table.setSelectionMode(
            QTableWidget.SelectionMode.ExtendedSelection
        )

        self.statistics_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.statistics_table.horizontalHeader().setStretchLastSection(
            True
        )

        statistics_layout.addWidget(
            self.statistics_table
        )

        warnings_group = QGroupBox(
            "Warnings and Diagnostics"
        )

        warnings_layout = QVBoxLayout(
            warnings_group
        )

        self.warnings_label = QLabel(
            "No warnings."
        )

        self.warnings_label.setWordWrap(
            True
        )

        warnings_layout.addWidget(
            self.warnings_label
        )

        button_layout = QHBoxLayout()

        self.copy_button = QPushButton(
            "Copy Results"
        )

        self.clear_button = QPushButton(
            "Clear Results"
        )

        self.copy_button.clicked.connect(
            self.copy_results
        )

        self.clear_button.clicked.connect(
            self.clear_results
        )

        button_layout.addWidget(
            self.copy_button
        )

        button_layout.addWidget(
            self.clear_button
        )

        self.copy_shortcut = QShortcut(
            QKeySequence.StandardKey.Copy,
            self,
        )

        self.copy_shortcut.activated.connect(
            self.copy_results
        )

        layout.addWidget(
            self.status_label
        )

        layout.addWidget(
            parameter_group
        )

        layout.addWidget(
            statistics_group
        )

        layout.addWidget(
            warnings_group
        )

        layout.addLayout(
            button_layout
        )

        layout.addStretch()

    def show_fit_result(
        self,
        result: OneDPeakFitResult | None,
    ):
        """Populate all panels from one fit result."""
        if result is None:
            self.clear_results()
            return

        self.status_label.setText(
            f"Fit status: {result.fit_status}"
        )

        self.show_peak_parameters(
            result.peak_results
        )

        self.show_statistics(
            result
        )

        warnings = list(
            result.warnings
        )

        if result.error_message:
            warnings.append(
                result.error_message
            )

        self.show_warnings(
            warnings
        )

    def show_peak_parameters(
        self,
        peaks: list[OneDPeakResult],
    ):
        """Populate one table row for every fitted peak."""
        self.parameter_table.setRowCount(
            len(peaks)
        )

        for row, peak in enumerate(
            peaks
        ):
            values = [
                peak.peak_number,
                peak.center,
                peak.height,
                peak.fwhm,
                peak.area,
                peak.center_error,
                peak.height_error,
                peak.fwhm_error,
            ]

            for column, value in enumerate(
                values
            ):
                display = self._display_value(
                    value
                )

                self.parameter_table.setItem(
                    row,
                    column,
                    QTableWidgetItem(
                        display
                    ),
                )

    def show_statistics(
        self,
        result: OneDPeakFitResult,
    ):
        """Populate fit statistics table."""
        rows = [
            (
                "Fit model",
                result.model_name,
            ),
            (
                "Fit status",
                result.fit_status,
            ),
            (
                "R²",
                result.r_squared,
            ),
            (
                "RSS",
                result.rss,
            ),
            (
                "RMSE",
                result.rmse,
            ),
            (
                "Reduced chi²",
                result.reduced_chi_squared,
            ),
            (
                "AIC",
                result.aic,
            ),
            (
                "BIC",
                result.bic,
            ),
            (
                "Parameter count",
                result.parameter_count,
            ),
            (
                "Degrees of freedom",
                result.degrees_of_freedom,
            ),
        ]

        self.statistics_table.setRowCount(
            len(rows)
        )

        for row, (
            name,
            value,
        ) in enumerate(rows):
            self.statistics_table.setItem(
                row,
                0,
                QTableWidgetItem(
                    name
                ),
            )

            self.statistics_table.setItem(
                row,
                1,
                QTableWidgetItem(
                    self._display_value(
                        value
                    )
                ),
            )

    def show_warnings(
        self,
        warnings: list[str],
    ):
        """Display fit warnings and diagnostic messages."""
        if warnings:
            text = "<br>".join(
                f"• {warning}"
                for warning in warnings
            )

        else:
            text = "No warnings."

        self.warnings_label.setText(
            text
        )

    def clear_results(self):
        """Clear all visible result tables and warning text."""
        self.status_label.setText(
            "No fit has been performed."
        )

        self.parameter_table.setRowCount(
            0
        )

        self.statistics_table.setRowCount(
            0
        )

        self.warnings_label.setText(
            "No warnings."
        )

    def copy_results(self):
        """Copy all peak parameters and statistics as tab-separated text."""
        lines = []

        lines.append(
            "Peak Parameters"
        )

        parameter_headers = [
            self.parameter_table.horizontalHeaderItem(
                column
            ).text()
            for column in range(
                self.parameter_table.columnCount()
            )
        ]

        lines.append(
            "\t".join(
                parameter_headers
            )
        )

        for row in range(
            self.parameter_table.rowCount()
        ):
            values = []

            for column in range(
                self.parameter_table.columnCount()
            ):
                item = self.parameter_table.item(
                    row,
                    column,
                )

                values.append(
                    item.text()
                    if item is not None
                    else ""
                )

            lines.append(
                "\t".join(
                    values
                )
            )

        lines.append("")

        lines.append(
            "Fit Statistics"
        )

        for row in range(
            self.statistics_table.rowCount()
        ):
            name_item = self.statistics_table.item(
                row,
                0,
            )

            value_item = self.statistics_table.item(
                row,
                1,
            )

            name = (
                name_item.text()
                if name_item is not None
                else ""
            )

            value = (
                value_item.text()
                if value_item is not None
                else ""
            )

            lines.append(
                f"{name}\t{value}"
            )

        lines.append("")

        lines.append(
            "Warnings and Diagnostics"
        )

        lines.append(
            self.warnings_label.text()
        )

        QApplication.clipboard().setText(
            "\n".join(lines)
        )

    @staticmethod
    def _display_value(
        value,
    ) -> str:
        """Return a readable string for table display."""
        if value is None:
            return "Unavailable"

        if isinstance(
            value,
            float,
        ):
            if not np.isfinite(
                value
            ):
                return "Unavailable"

            return f"{value:.8g}"

        return str(value)