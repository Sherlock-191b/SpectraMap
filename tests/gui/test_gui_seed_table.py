# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The editable table of starting values for peak fits."""

import pytest
from PySide6.QtCore import Qt

from spectramap.gui.seed_table import SeedTable

pytestmark = pytest.mark.gui


@pytest.fixture
def table(qtbot):
    widget = SeedTable()
    qtbot.addWidget(widget)
    return widget


def fill(table, rows):
    table.set_seeds(len(rows), [])

    for row, values in enumerate(rows):
        for column, text in enumerate(values):
            table.item(row, column).setText(text)


class TestLayout:
    def test_columns_headers_and_size_limits(self, table):
        assert table.columnCount() == 4 and table.rowCount() == 0
        assert [table.horizontalHeaderItem(i).text() for i in range(4)] == ["Center", "Height", "FWHM", "Mixing"]
        assert (table.minimumHeight(), table.maximumHeight()) == (140, 190)

    def test_the_mixing_column_can_be_hidden_and_shown(self, table):
        assert not table.isColumnHidden(3)

        table.show_mixing(False)
        assert table.isColumnHidden(3)

        table.show_mixing(True)
        assert not table.isColumnHidden(3)


class TestSetSeeds:
    def test_rows_hold_the_given_values_and_blanks_elsewhere(self, table):
        table.set_seeds(2, [{"center": 10, "height": 5.0, "fwhm": 12.3456789}])

        assert table.rowCount() == 2
        assert [table.item(0, c).text() for c in range(4)] == ["10", "5", "12.3457", ""]
        assert [table.item(1, c).text() for c in range(4)] == ["", "", "", ""]
        assert table.syncing is False

    def test_every_cell_is_editable_and_starts_unticked(self, table):
        table.set_seeds(1, [])

        for column in range(4):
            item = table.item(0, column)
            assert item.checkState() == Qt.CheckState.Unchecked
            assert item.flags() & Qt.ItemFlag.ItemIsUserCheckable and item.flags() & Qt.ItemFlag.ItemIsEditable

    def test_a_second_call_replaces_the_previous_content(self, table):
        table.set_seeds(3, [{"center": 1}, {"center": 2}, {"center": 3}])

        table.set_seeds(1, [{"center": 9}])

        assert table.rowCount() == 1 and table.item(0, 0).text() == "9"

    def test_a_missing_value_stays_blank_and_zero_rows_are_allowed(self, table):
        table.set_seeds(1, [{"center": None, "height": 2}])

        assert table.item(0, 0).text() == "" and table.item(0, 1).text() == "2"

        table.set_seeds(0, [])

        assert table.rowCount() == 0


class TestReadSeeds:
    def test_the_row_count_must_match_the_peak_count(self, table):
        fill(table, [("10", "", "", "")])

        with pytest.raises(ValueError, match="does not match the peak count"):
            table.read_seeds(2, uses_mixing=False)

    def test_only_filled_values_are_returned(self, table):
        fill(table, [("10", "", "", ""), ("  20.5 ", "3", "2", "0.4")])

        assert table.read_seeds(2, uses_mixing=True) == [
            {"center": 10.0},
            {"center": 20.5, "height": 3.0, "fwhm": 2.0, "mixing": 0.4},
        ]

    def test_mixing_is_ignored_when_the_model_has_none(self, table):
        fill(table, [("10", "5", "2", "not a number")])

        assert table.read_seeds(1, uses_mixing=False) == [{"center": 10.0, "height": 5.0, "fwhm": 2.0}]

    def test_ticked_cells_are_reported_as_fixed(self, table):
        fill(table, [("10", "5", "", "")])
        table.item(0, 0).setCheckState(Qt.CheckState.Checked)
        table.item(0, 1).setCheckState(Qt.CheckState.Checked)

        assert table.read_seeds(1, uses_mixing=False) == [
            {"center": 10.0, "fixed_center": True, "height": 5.0, "fixed_height": True}
        ]

    def test_a_missing_center_is_an_error(self, table):
        fill(table, [("10", "", "", ""), ("", "5", "", "")])

        with pytest.raises(ValueError, match="Peak 2 needs a center"):
            table.read_seeds(2, uses_mixing=False)

    def test_a_row_without_any_cell_items_also_needs_a_center(self, table):
        table.setRowCount(1)

        with pytest.raises(ValueError, match="Peak 1 needs a center"):
            table.read_seeds(1, uses_mixing=False)

    def test_a_fixed_value_cannot_be_blank(self, table):
        fill(table, [("10", "", "", "")])
        table.item(0, 1).setCheckState(Qt.CheckState.Checked)

        with pytest.raises(ValueError, match="the fixed height needs a value"):
            table.read_seeds(1, uses_mixing=False)

    def test_text_that_is_not_a_number_is_named_in_the_error(self, table):
        fill(table, [("abc", "", "", "")])

        with pytest.raises(ValueError, match="'abc' is not a number for center"):
            table.read_seeds(1, uses_mixing=False)

    @pytest.mark.parametrize("text", ["nan", "inf", "-inf"])
    def test_non_finite_numbers_are_rejected(self, table, text):
        fill(table, [("10", text, "", "")])

        with pytest.raises(ValueError, match="the height must be a finite number"):
            table.read_seeds(1, uses_mixing=False)

    def test_the_center_must_lie_inside_the_fitting_range(self, table):
        fill(table, [("7", "", "", "")])

        with pytest.raises(ValueError, match=r"the center 7 is outside the fitting range \(0 to 5\)"):
            table.read_seeds(1, uses_mixing=False, x_min=0.0, x_max=5.0)

    @pytest.mark.parametrize("text", ["0", "5"])
    def test_the_limits_of_the_range_are_allowed(self, table, text):
        fill(table, [(text, "", "", "")])

        assert table.read_seeds(1, uses_mixing=False, x_min=0.0, x_max=5.0) == [{"center": float(text)}]

    def test_a_center_is_not_checked_without_a_range(self, table):
        fill(table, [("1e6", "", "", "")])

        assert table.read_seeds(1, uses_mixing=False) == [{"center": 1e6}]

    @pytest.mark.parametrize("text", ["0", "-2"])
    def test_the_fwhm_must_be_positive(self, table, text):
        fill(table, [("10", "", text, "")])

        with pytest.raises(ValueError, match="the FWHM must be positive"):
            table.read_seeds(1, uses_mixing=False)

    @pytest.mark.parametrize("text", ["1.5", "-0.1"])
    def test_the_mixing_must_be_between_zero_and_one(self, table, text):
        fill(table, [("10", "", "", text)])

        with pytest.raises(ValueError, match="the mixing must be between 0 and 1"):
            table.read_seeds(1, uses_mixing=True)

    @pytest.mark.parametrize("text", ["0", "1"])
    def test_the_mixing_limits_are_allowed(self, table, text):
        fill(table, [("10", "", "", text)])

        assert table.read_seeds(1, uses_mixing=True) == [{"center": 10.0, "mixing": float(text)}]
