# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The spreadsheet-style paste table and its dialog."""

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QPushButton, QTableWidgetItem, QTableWidgetSelectionRange

from spectramap.gui import paste_data_dialog as module
from spectramap.gui.paste_data_dialog import (
    INITIAL_ROWS,
    MINIMUM_POINTS,
    ROW_GROWTH,
    PasteDataDialog,
    _PasteTable,
    _split_line,
)

pytestmark = pytest.mark.gui


@pytest.mark.parametrize("line, expected", [
    ("1\t2", ["1", "2"]),
    ("1;2", ["1", "2"]),
    ("1,2", ["1", "2"]),
    ("1 2", ["1", "2"]),
    ("  1 ,  2 ", ["1", "2"]),
    ("1, 2\t3", ["1, 2", "3"]),
    ("1;2,3", ["1", "2,3"]),
    ("5", ["5"]),
    ("", []),
    ("1\t\t3", ["1", "", "3"]),
])
def test_a_pasted_line_is_split_by_the_strongest_separator(line, expected):
    assert _split_line(line) == expected


@pytest.fixture
def table(qtbot):
    widget = _PasteTable(5)
    qtbot.addWidget(widget)
    return widget


def fill(table, rows):
    for row, (x_text, y_text) in enumerate(rows):
        if x_text is not None:
            table.setItem(row, 0, QTableWidgetItem(x_text))

        if y_text is not None:
            table.setItem(row, 1, QTableWidgetItem(y_text))


def texts(table, rows, columns=2):
    return [[table.item(r, c).text() if table.item(r, c) else None for c in range(columns)] for r in range(rows)]


class TestReadValues:
    def test_complete_rows_are_returned_as_arrays_and_empty_rows_ignored(self, table):
        fill(table, [("1", "10"), (None, None), (" 2.5 ", "20"), ("3", "-4e1")])

        x, y = table.read_values()

        assert x.tolist() == [1.0, 2.5, 3.0] and y.tolist() == [10.0, 20.0, -40.0]
        assert isinstance(x, np.ndarray) and isinstance(y, np.ndarray)

    def test_blank_text_counts_as_empty(self, table):
        fill(table, [("1", "1"), ("  ", ""), ("2", "2"), ("3", "3")])

        assert table.read_values()[0].tolist() == [1.0, 2.0, 3.0]

    @pytest.mark.parametrize("rows, message", [
        ([("1", "1"), ("2", None), ("3", "3")], "Row 2 has no Y value. Fill both columns or clear the row."),
        ([(None, "1"), ("2", "2"), ("3", "3")], "Row 1 has no X value. Fill both columns or clear the row."),
        ([("1", "1"), ("abc", "2"), ("3", "3")], "Row 2, column X: 'abc' is not a number."),
        ([("1", "1"), ("2", "2,5"), ("3", "3")], "Row 2, column Y: '2,5' is not a number."),
        ([("1", "1"), ("nan", "2"), ("3", "3")], "Row 2, column X: 'nan' is not a finite number."),
        ([("1", "1"), ("2", "inf"), ("3", "3")], "Row 2, column Y: 'inf' is not a finite number."),
    ])
    def test_problems_are_named_with_their_row_and_column(self, table, rows, message):
        fill(table, rows)

        with pytest.raises(ValueError) as error:
            table.read_values()

        assert str(error.value) == message

    def test_too_few_rows_are_refused(self, table):
        fill(table, [("1", "1"), ("2", "2")])

        with pytest.raises(ValueError, match=f"At least {MINIMUM_POINTS} complete rows of X and Y values are needed"):
            table.read_values()

    def test_an_empty_table_is_refused(self, table):
        with pytest.raises(ValueError, match="At least 3 complete rows"):
            table.read_values()


class TestClipboard:
    def set_clipboard(self, text):
        QApplication.clipboard().setText(text)

    def test_two_columns_are_pasted_from_the_top_left_by_default(self, table):
        self.set_clipboard("1\t10\n2\t20\n3\t30\n\n   \n")

        table.paste_clipboard()

        assert texts(table, 4) == [["1", "10"], ["2", "20"], ["3", "30"], [None, None]]

    def test_pasting_starts_at_the_current_cell_and_drops_extra_columns(self, table):
        table.setCurrentCell(1, 1)
        self.set_clipboard("5;6;7\n8;9;10")

        table.paste_clipboard()

        assert table.item(1, 1).text() == "5" and table.item(2, 1).text() == "8"
        assert table.item(1, 0) is None and table.columnCount() == 2

    def test_a_single_column_can_be_pasted_into_y(self, table):
        table.setCurrentCell(0, 1)
        self.set_clipboard("1\n2\n3")

        table.paste_clipboard()

        assert [table.item(r, 1).text() for r in range(3)] == ["1", "2", "3"]

    def test_long_pastes_grow_the_table(self, table):
        self.set_clipboard("\n".join(f"{i}\t{i}" for i in range(12)))

        table.paste_clipboard()

        assert table.rowCount() == 12 + ROW_GROWTH and table.item(11, 0).text() == "11"

    def test_an_empty_clipboard_changes_nothing(self, table):
        self.set_clipboard("\n  \n")

        table.paste_clipboard()

        assert texts(table, 1) == [[None, None]] and table.rowCount() == 5

    def test_the_selection_is_copied_as_tab_separated_text(self, table):
        fill(table, [("1", "10"), ("2", None), ("3", "30")])
        table.setRangeSelected(QTableWidgetSelectionRange(0, 0, 2, 1), True)

        table.copy_selection()

        assert QApplication.clipboard().text() == "1\t10\n2\t\n3\t30"

    def test_copying_without_a_selection_leaves_the_clipboard_alone(self, table):
        self.set_clipboard("keep me")

        table.copy_selection()

        assert QApplication.clipboard().text() == "keep me"

    def test_ctrl_v_pastes_and_ctrl_c_copies(self, table, qtbot):
        self.set_clipboard("1\t10\n2\t20")

        qtbot.keyClick(table, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)

        assert texts(table, 2) == [["1", "10"], ["2", "20"]]

        table.setRangeSelected(QTableWidgetSelectionRange(0, 0, 1, 0), True)
        self.set_clipboard("old")

        qtbot.keyClick(table, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)

        assert QApplication.clipboard().text() == "1\n2"

    @pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
    def test_delete_and_backspace_clear_the_selected_cells(self, table, qtbot, key):
        fill(table, [("1", "10"), ("2", "20")])
        table.setRangeSelected(QTableWidgetSelectionRange(0, 0, 0, 1), True)

        qtbot.keyClick(table, key)

        assert texts(table, 2) == [["", ""], ["2", "20"]]


@pytest.fixture
def dialog(qtbot):
    widget = PasteDataDialog()
    qtbot.addWidget(widget)
    return widget


def button(dialog, text):
    return next(b for b in dialog.findChildren(QPushButton) if b.text().replace("&", "") == text)


class TestDialog:
    def test_initial_state(self, dialog):
        assert dialog.windowTitle() == "Paste Data"
        assert dialog.table.rowCount() == INITIAL_ROWS and dialog.table.columnCount() == 2
        assert dialog.x_values is None and dialog.y_values is None
        assert {b.text().replace("&", "") for b in dialog.findChildren(QPushButton)} == {"Use Data", "Cancel", "Clear"}

    def test_the_table_grows_when_the_cursor_nears_the_end(self, dialog):
        dialog.table.setCurrentCell(INITIAL_ROWS - 2, 0)

        assert dialog.table.rowCount() == INITIAL_ROWS + ROW_GROWTH

    def test_the_table_does_not_grow_in_the_middle(self, dialog):
        dialog.table.setCurrentCell(50, 0)

        assert dialog.table.rowCount() == INITIAL_ROWS

    def test_clear_empties_the_table_and_restores_its_size(self, dialog):
        dialog.table.setItem(0, 0, QTableWidgetItem("1"))
        dialog.table.setRowCount(500)

        button(dialog, "Clear").click()

        assert dialog.table.rowCount() == INITIAL_ROWS and dialog.table.item(0, 0) is None

    def test_use_data_accepts_valid_values(self, dialog):
        fill(dialog.table, [("1", "10"), ("2", "20"), ("3", "30")])

        button(dialog, "Use Data").click()

        assert dialog.result() == QDialog.DialogCode.Accepted.value
        assert dialog.x_values.tolist() == [1.0, 2.0, 3.0] and dialog.y_values.tolist() == [10.0, 20.0, 30.0]

    def test_invalid_values_are_reported_and_the_dialog_stays_open(self, dialog, monkeypatch):
        shown = []

        class FakeBox:
            @staticmethod
            def warning(*args):
                shown.append(args)

        monkeypatch.setattr(module, "QMessageBox", FakeBox)
        fill(dialog.table, [("1", "10"), ("x", "20"), ("3", "30")])

        button(dialog, "Use Data").click()

        assert shown == [(dialog, "Paste Data", "Row 2, column X: 'x' is not a number.")]
        assert dialog.result() != QDialog.DialogCode.Accepted.value and dialog.x_values is None

    def test_cancel_rejects(self, dialog):
        button(dialog, "Cancel").click()

        assert dialog.result() == QDialog.DialogCode.Rejected.value
