# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The "Paste data" option: text or cells to a 1D dataset."""

import numpy as np
import pytest

from spectramap.core.constants import DUPLICATE_X_AVERAGE
from spectramap.core.errors import DataShapeError, DuplicateXError
from spectramap.data.one_d_paste import (
    create_one_d_dataset_from_cells,
    create_one_d_dataset_from_values,
    split_pasted_text,
)


class TestSplitPastedText:
    @pytest.mark.parametrize("text", [
        "1\t2\n3\t4",
        "1 2\n3 4",
        "1,2\n3,4",
        "1;2\n3;4",
        "  1   2  \n\n 3   4 \n",
    ])
    def test_common_layouts(self, text):
        assert split_pasted_text(text) == (["1", "3"], ["2", "4"])

    def test_column_headings_are_dropped(self):
        x_cells, y_cells = split_pasted_text("Wavelength\tIntensity\n400\t10\n500\t20")

        assert x_cells == ["400", "500"]
        assert y_cells == ["10", "20"]

    def test_comment_lines_are_skipped(self):
        assert split_pasted_text("# note\n1 2\n3 4") == (["1", "3"], ["2", "4"])

    def test_decimal_commas_are_kept_as_text(self):
        assert split_pasted_text("1,5;2,5\n3,5;4,5") == (["1,5", "3,5"], ["2,5", "4,5"])

    def test_more_than_two_columns(self):
        with pytest.raises(DataShapeError, match="exactly two columns"):
            split_pasted_text("1 2 3\n4 5 6")

    def test_rows_of_different_widths(self):
        with pytest.raises(DataShapeError, match="exactly two columns"):
            split_pasted_text("1 2\n3 4 5")

    @pytest.mark.parametrize("text", ["", "   \n\n", "# only a comment"])
    def test_nothing_to_import(self, text):
        with pytest.raises(DataShapeError, match="no values to import"):
            split_pasted_text(text)

    def test_headings_without_values(self):
        with pytest.raises(DataShapeError, match="below the column headings"):
            split_pasted_text("x\ty")


class TestCreateFromCells:
    def test_basic_dataset(self):
        dataset = create_one_d_dataset_from_cells(["1", "2", "3"], ["4", "5", "6"])

        assert dataset.x_values.tolist() == [1.0, 2.0, 3.0]
        assert dataset.y_values.tolist() == [4.0, 5.0, 6.0]
        assert dataset.dataset_name == "pasted_data"
        assert dataset.source_path is None
        assert dataset.metadata["source_type"] == "pasted_values"
        assert dataset.metadata["decimal_comma"] is False

    def test_labels_and_units(self):
        dataset = create_one_d_dataset_from_cells(
            ["1", "2"], ["3", "4"], dataset_name="run", x_label="Shift",
            y_label="Counts", x_unit="cm-1", y_unit="a.u.",
        )

        assert dataset.dataset_name == "run"
        assert dataset.x_axis_text == "Shift (cm-1)"
        assert dataset.y_axis_text == "Counts (a.u.)"

    def test_rows_with_both_cells_empty_are_ignored(self):
        dataset = create_one_d_dataset_from_cells(["1", "", "3"], ["4", "  ", "6"])

        assert dataset.point_count == 2

    def test_data_is_sorted(self):
        dataset = create_one_d_dataset_from_cells(["3", "1", "2"], ["9", "1", "4"])

        assert dataset.x_values.tolist() == [1.0, 2.0, 3.0]
        assert dataset.y_values.tolist() == [1.0, 4.0, 9.0]

    def test_decimal_commas_are_detected(self):
        dataset = create_one_d_dataset_from_cells(["1,5", "2,5", "3,5"], ["1,0", "2,0", "4,0"])

        assert dataset.x_values.tolist() == [1.5, 2.5, 3.5]
        assert dataset.metadata["decimal_comma"] is True

    def test_mixed_commas_and_dots_are_not_decimal_commas(self):
        with pytest.raises(DataShapeError, match="problems"):
            create_one_d_dataset_from_cells(["1,5", "2.5"], ["1", "2"])

    def test_missing_cell_names_its_row(self):
        with pytest.raises(DataShapeError, match="row 2 is empty"):
            create_one_d_dataset_from_cells(["1", "2", "3"], ["4", "", "6"])

    def test_columns_of_different_length(self):
        with pytest.raises(DataShapeError, match="row 3"):
            create_one_d_dataset_from_cells(["1", "2", "3"], ["4", "5"])

    def test_problems_in_both_columns_are_reported_together(self):
        with pytest.raises(DataShapeError) as error:
            create_one_d_dataset_from_cells(["a", "2"], ["3", "b"])

        assert "'x'" in str(error.value) and "'y'" in str(error.value)

    def test_nothing_to_import(self):
        with pytest.raises(DataShapeError, match="no values to import"):
            create_one_d_dataset_from_cells(["", " "], ["", ""])

    def test_one_point_is_not_enough(self):
        with pytest.raises(DataShapeError):
            create_one_d_dataset_from_cells(["1"], ["2"])

    def test_repeated_x_values(self):
        with pytest.raises(DuplicateXError):
            create_one_d_dataset_from_cells(["1", "2", "2"], ["1", "2", "3"])

        dataset = create_one_d_dataset_from_cells(
            ["1", "2", "2"], ["1", "2", "4"], duplicate_policy=DUPLICATE_X_AVERAGE
        )

        assert dataset.y_values.tolist() == [1.0, 3.0]


class TestCreateFromValues:
    def test_numeric_arrays(self):
        dataset = create_one_d_dataset_from_values([3, 1, 2], [9, 1, 4], dataset_name="run")

        assert dataset.x_values.tolist() == [1.0, 2.0, 3.0]
        assert dataset.dataset_name == "run"
        assert dataset.metadata["source_type"] == "pasted_values"
        assert dataset.source_path is None

    def test_numbers_given_as_text_are_converted(self):
        dataset = create_one_d_dataset_from_values(["1", "2"], ["3", "4"])

        assert dataset.y_values.tolist() == [3.0, 4.0]

    def test_two_dimensional_input_is_flattened(self):
        dataset = create_one_d_dataset_from_values(np.array([[1, 2]]), np.array([[3, 4]]))

        assert dataset.point_count == 2

    def test_unequal_lengths(self):
        with pytest.raises(DataShapeError):
            create_one_d_dataset_from_values([1, 2, 3], [1, 2])

    def test_non_finite_values(self):
        with pytest.raises(DataShapeError):
            create_one_d_dataset_from_values([1, 2, 3], [1, np.nan, 3])

    def test_repeated_x_values(self):
        with pytest.raises(DuplicateXError):
            create_one_d_dataset_from_values([1, 1, 2], [1, 2, 3])
