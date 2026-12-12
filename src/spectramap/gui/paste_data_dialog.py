# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Spreadsheet-style dialog for typing or pasting X and Y values."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

INITIAL_ROWS = 200
ROW_GROWTH = 100
MINIMUM_POINTS = 3


def _split_line(line: str) -> list[str]:
    """Split one pasted line into cells (tab, semicolon, comma or space)."""
    if "\t" in line:
        parts = line.split("\t")
    elif ";" in line:
        parts = line.split(";")
    elif "," in line:
        parts = line.split(",")
    else:
        parts = line.split()

    return [part.strip() for part in parts]


class _PasteTable(QTableWidget):
    """Two-column table with spreadsheet-style paste, copy and clear."""

    def __init__(self, rows: int):
        super().__init__(rows, 2)

        self.setHorizontalHeaderLabels(["X", "Y"])

        self.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )

        self.horizontalHeader().setStretchLastSection(True)

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.StandardKey.Paste):
            self.paste_clipboard()
            return

        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_selection()
            return

        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            for item in self.selectedItems():
                item.setText("")
            return

        super().keyPressEvent(event)

    def paste_clipboard(self):
        lines = QApplication.clipboard().text().splitlines()

        while lines and not lines[-1].strip():
            lines.pop()

        if not lines:
            return

        start_row = max(self.currentRow(), 0)
        start_column = max(self.currentColumn(), 0)

        needed = start_row + len(lines)

        self.setUpdatesEnabled(False)

        if needed > self.rowCount():
            self.setRowCount(needed + ROW_GROWTH)

        for offset, line in enumerate(lines):
            for column_offset, part in enumerate(_split_line(line)):
                column = start_column + column_offset

                if column > 1:
                    break

                self.setItem(
                    start_row + offset,
                    column,
                    QTableWidgetItem(part),
                )

        self.setUpdatesEnabled(True)

    def copy_selection(self):
        ranges = self.selectedRanges()

        if not ranges:
            return

        selected = ranges[0]

        rows = []

        for row in range(selected.topRow(), selected.bottomRow() + 1):
            cells = []

            for column in range(
                selected.leftColumn(),
                selected.rightColumn() + 1,
            ):
                item = self.item(row, column)

                cells.append(item.text() if item else "")

            rows.append("\t".join(cells))

        QApplication.clipboard().setText("\n".join(rows))

    def _text(self, row: int, column: int) -> str:
        item = self.item(row, column)

        return item.text().strip() if item else ""

    def read_values(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (x, y) arrays or raise ValueError with a plain message."""
        x_values: list[float] = []
        y_values: list[float] = []

        for row in range(self.rowCount()):
            x_text = self._text(row, 0)
            y_text = self._text(row, 1)

            if not x_text and not y_text:
                continue

            if not x_text or not y_text:
                missing = "X" if not x_text else "Y"

                raise ValueError(
                    f"Row {row + 1} has no {missing} value. "
                    "Fill both columns or clear the row."
                )

            parsed = []

            for column_name, text in (("X", x_text), ("Y", y_text)):
                try:
                    value = float(text)
                except ValueError:
                    raise ValueError(
                        f"Row {row + 1}, column {column_name}: "
                        f"'{text}' is not a number."
                    ) from None

                if not np.isfinite(value):
                    raise ValueError(
                        f"Row {row + 1}, column {column_name}: "
                        f"'{text}' is not a finite number."
                    )

                parsed.append(value)

            x_values.append(parsed[0])
            y_values.append(parsed[1])

        if len(x_values) < MINIMUM_POINTS:
            raise ValueError(
                f"At least {MINIMUM_POINTS} complete rows of X and Y "
                "values are needed."
            )

        return np.array(x_values), np.array(y_values)


class PasteDataDialog(QDialog):
    """Dialog that returns pasted or typed X and Y arrays."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Paste Data")

        self.resize(420, 560)

        self.x_values: np.ndarray | None = None
        self.y_values: np.ndarray | None = None

        layout = QVBoxLayout(self)

        instructions = QLabel(
            "Type values or paste them with Ctrl+V. Paste X and Y "
            "together as two columns, or click the first cell of a "
            "column and paste that column alone. Empty rows are ignored."
        )

        instructions.setWordWrap(True)

        self.table = _PasteTable(INITIAL_ROWS)

        self.table.currentCellChanged.connect(self._grow_if_needed)

        clear_button = QPushButton("Clear")

        clear_button.clicked.connect(self._clear)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )

        buttons.button(
            QDialogButtonBox.StandardButton.Ok
        ).setText("Use Data")

        buttons.addButton(
            clear_button,
            QDialogButtonBox.ButtonRole.ResetRole,
        )

        buttons.accepted.connect(self.accept)

        buttons.rejected.connect(self.reject)

        layout.addWidget(instructions)

        layout.addWidget(self.table)

        layout.addWidget(buttons)

    def _grow_if_needed(self, row: int, column: int, *_):
        if row >= self.table.rowCount() - 3:
            self.table.setRowCount(
                self.table.rowCount() + ROW_GROWTH
            )

    def _clear(self):
        self.table.clearContents()

        self.table.setRowCount(INITIAL_ROWS)

    def accept(self):
        try:
            x_values, y_values = self.table.read_values()
        except ValueError as exc:
            QMessageBox.warning(self, "Paste Data", str(exc))
            return

        self.x_values = x_values
        self.y_values = y_values

        super().accept()


if __name__ == "__main__":  # pragma: no cover
    import sys

    application = QApplication(sys.argv)

    dialog = PasteDataDialog()

    if dialog.exec():
        print(
            len(dialog.x_values),
            dialog.x_values[:3],
            dialog.y_values[:3],
        )