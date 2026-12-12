# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Reading generic 1D tables and turning two columns into a dataset."""

from pathlib import Path

import pytest

from spectramap.core.constants import DUPLICATE_X_AVERAGE
from spectramap.core.errors import DataShapeError, DuplicateXError
from spectramap.data.one_d_loader import (
    OneDTable,
    check_one_d_arrays,
    choose_delimiter,
    create_one_d_dataset,
    create_one_d_dataset_from_arrays,
    data_lines,
    detect_delimiter,
    get_column_names,
    get_numeric_column,
    infer_dataset_name,
    is_numeric_row,
    load_table,
    parse_table_text,
    read_text_table,
    split_line,
)


def write(tmp_path, name, text, encoding="utf-8"):
    path = tmp_path / name
    path.write_text(text, encoding=encoding)
    return path


class TestLinesAndCells:
    def test_data_lines_skip_blank_and_comment_lines(self):
        text = "# note\n\n// other\n  1 2  \n\n3 4\n"

        assert data_lines(text) == ["1 2", "3 4"]

    def test_data_lines_drop_a_byte_order_mark(self):
        assert data_lines("\ufeff1 2\n3 4") == ["1 2", "3 4"]

    def test_split_on_tabs(self):
        assert split_line("1\t 2 \t3", "\t") == ["1", "2", "3"]

    def test_split_on_whitespace(self):
        assert split_line("  1   2\t3 ", None) == ["1", "2", "3"]

    def test_split_respects_quotes(self):
        assert split_line('"a,b", c', ",") == ["a,b", "c"]

    def test_is_numeric_row(self):
        assert is_numeric_row(["1", "2.5", "-3e2"])
        assert not is_numeric_row(["1", "abc"])
        assert not is_numeric_row([])
        assert not is_numeric_row(["1", ""])

    def test_decimal_comma_is_only_numeric_when_requested(self):
        assert not is_numeric_row(["1,5"])
        assert is_numeric_row(["1,5"], decimal_comma=True)


class TestChooseDelimiter:
    @pytest.mark.parametrize("lines, expected", [
        (["1\t2", "3\t4", "5\t6"], ("\t", False)),
        (["1;2", "3;4", "5;6"], (";", False)),
        (["1,2", "3,4", "5,6"], (",", False)),
        (["1 2", "3 4", "5 6"], (None, False)),
        (["x\ty", "1\t2", "3\t4"], ("\t", False)),
        (["x,y", "1,2", "3,4"], (",", False)),
    ])
    def test_common_layouts(self, lines, expected):
        assert choose_delimiter(lines) == expected

    def test_semicolon_with_decimal_comma(self):
        assert choose_delimiter(["1,5;2,5", "3,5;4,5", "5,5;6,5"]) == (";", True)

    def test_whitespace_with_decimal_comma(self):
        assert choose_delimiter(["1,5 2,5", "3,5 4,5", "5,5 6,5"]) == (None, True)

    def test_a_single_column_has_no_delimiter(self):
        assert choose_delimiter(["1", "2", "3"]) == (None, False)


class TestDetectDelimiter:
    def test_detects_from_a_file(self, tmp_path):
        assert detect_delimiter(write(tmp_path, "a.txt", "1;2\n3;4\n")) == ";"

    def test_file_without_data(self, tmp_path):
        with pytest.raises(DataShapeError):
            detect_delimiter(write(tmp_path, "a.txt", "# only a comment\n"))


class TestParseTableText:
    def test_header_row_names_the_columns(self):
        table = parse_table_text("Shift,Counts\n1,10\n2,20\n", "a.csv")

        assert table.column_names == ["Shift", "Counts"]
        assert table.has_header
        assert table.rows == [["1", "10"], ["2", "20"]]
        assert table.delimiter == ","

    def test_without_a_header_columns_are_numbered(self):
        table = parse_table_text("1 10\n2 20\n", "a.txt")

        assert table.column_names == ["Column 1", "Column 2"]
        assert not table.has_header
        assert len(table.rows) == 2

    def test_whitespace_delimiter_is_named(self):
        assert parse_table_text("1 10\n2 20\n", "a.txt").delimiter == "whitespace"

    def test_empty_heading_gets_a_number(self):
        table = parse_table_text("x,,z\n1,2,3\n", "a.csv")

        assert table.column_names == ["x", "Column 2", "z"]

    def test_decimal_comma_is_recorded(self):
        table = parse_table_text("x;y\n1,5;2,5\n3,5;4,5\n", "a.csv")

        assert table.decimal_comma
        assert table.delimiter == ";"

    def test_source_path_is_kept(self):
        assert parse_table_text("1 2\n3 4\n", "folder/a.txt").source_path == Path("folder/a.txt")

    def test_empty_text(self):
        with pytest.raises(DataShapeError):
            parse_table_text("\n# comment\n", "a.txt")

    def test_header_without_rows(self):
        with pytest.raises(DataShapeError, match="no data rows"):
            parse_table_text("x,y\n", "a.csv")


class TestLoadTable:
    @pytest.mark.parametrize("name", ["a.csv", "a.txt", "a.dat", "a.tsv", "a.asc", "A.CSV"])
    def test_supported_extensions(self, tmp_path, name):
        path = write(tmp_path, name, "1 2\n3 4\n")

        assert load_table(path).rows == [["1", "2"], ["3", "4"]]

    @pytest.mark.parametrize("name", ["a.xls", "a.xlsx"])
    def test_excel_files_get_an_explanation(self, tmp_path, name):
        with pytest.raises(DataShapeError, match="Excel"):
            load_table(tmp_path / name)

    def test_unsupported_extension(self, tmp_path):
        with pytest.raises(DataShapeError, match="Unsupported"):
            load_table(tmp_path / "a.pdf")

    def test_read_text_table_missing_file(self, tmp_path):
        with pytest.raises(DataShapeError):
            read_text_table(tmp_path / "absent.csv")

    def test_utf16_file(self, tmp_path):
        path = write(tmp_path, "a.txt", "x\ty\n1\t2\n", encoding="utf-16")

        assert load_table(path).column_names == ["x", "y"]


class TestColumns:
    @pytest.fixture
    def table(self):
        return OneDTable(
            source_path=Path("t.csv"), column_names=["a", "b"],
            rows=[["1", "10"], ["2", "20"], ["3", "30"]],
            delimiter=",", has_header=True,
        )

    def test_column_names_are_a_copy(self, table):
        names = get_column_names(table)
        names.append("zzz")

        assert table.column_names == ["a", "b"]

    def test_by_index_and_by_name(self, table):
        assert get_numeric_column(table, 1).tolist() == [10.0, 20.0, 30.0]
        assert get_numeric_column(table, "a").tolist() == [1.0, 2.0, 3.0]

    def test_unknown_name(self, table):
        with pytest.raises(KeyError):
            get_numeric_column(table, "nope")

    @pytest.mark.parametrize("index", [2, -1])
    def test_index_out_of_range(self, table, index):
        with pytest.raises(IndexError):
            get_numeric_column(table, index)

    def test_text_in_a_numeric_column(self, table):
        table.rows[1][1] = "oops"

        with pytest.raises(DataShapeError, match="Column 'b'"):
            get_numeric_column(table, "b")

    def test_short_row(self, table):
        table.rows[2] = ["3"]

        with pytest.raises(DataShapeError, match="fewer columns"):
            get_numeric_column(table, "b")

    def test_decimal_comma_table(self):
        table = OneDTable(Path("t"), ["a"], [["1,5"], ["2,5"]], ";", True, decimal_comma=True)

        assert get_numeric_column(table, "a").tolist() == [1.5, 2.5]


def test_dataset_name_is_the_file_stem():
    assert infer_dataset_name("folder/sample.1.csv") == "sample.1"


class TestCheckArrays:
    def test_good_arrays_pass(self):
        assert check_one_d_arrays([1, 2, 3], [4, 5, 6], "name") is None

    @pytest.mark.parametrize("x, y", [
        ([1, 2, 3], [1, 2]),
        ([1], [1]),
        ([1, float("nan")], [1, 2]),
        ([], []),
    ])
    def test_bad_arrays(self, x, y):
        with pytest.raises(DataShapeError):
            check_one_d_arrays(x, y, "name")


class TestCreateFromArrays:
    def test_sorted_dataset_with_defaults(self):
        dataset = create_one_d_dataset_from_arrays([3, 1, 2], [9, 1, 4])

        assert dataset.x_values.tolist() == [1.0, 2.0, 3.0]
        assert dataset.y_values.tolist() == [1.0, 4.0, 9.0]
        assert dataset.dataset_name == "separate_xy_data"
        assert dataset.source_path == Path("separate_xy_import")
        assert dataset.metadata["source_type"] == "separate_x_y_files"

    def test_labels_units_and_extra_metadata(self):
        dataset = create_one_d_dataset_from_arrays(
            [1, 2], [3, 4], dataset_name="run", x_label="Shift", x_unit="cm-1",
            source_path="data/run.txt", metadata={"note": "ok"},
        )

        assert dataset.x_axis_text == "Shift (cm-1)"
        assert dataset.source_path == Path("data/run.txt")
        assert dataset.metadata["note"] == "ok"
        assert dataset.metadata["source_type"] == "separate_x_y_files"

    def test_repeated_x_raises_unless_averaging(self):
        with pytest.raises(DuplicateXError):
            create_one_d_dataset_from_arrays([1, 2, 2], [1, 2, 3])

        dataset = create_one_d_dataset_from_arrays(
            [1, 2, 2], [1, 2, 4], duplicate_policy=DUPLICATE_X_AVERAGE
        )

        assert dataset.y_values.tolist() == [1.0, 3.0]

    def test_too_few_points(self):
        with pytest.raises(DataShapeError):
            create_one_d_dataset_from_arrays([1], [1])


class TestCreateFromFile:
    def test_named_columns_and_labels_come_from_the_header(self, tmp_path):
        path = write(tmp_path, "sample_a.csv", "Wavenumber,Intensity\n1,10\n2,20\n3,30\n")

        dataset = create_one_d_dataset(path, "Wavenumber", "Intensity")

        assert dataset.x_values.tolist() == [1.0, 2.0, 3.0]
        assert dataset.y_values.tolist() == [10.0, 20.0, 30.0]
        assert dataset.dataset_name == "sample_a"
        assert (dataset.x_label, dataset.y_label) == ("Wavenumber", "Intensity")
        assert dataset.source_path == path
        assert dataset.metadata["has_header"] is True
        assert dataset.metadata["delimiter"] == ","

    def test_unsorted_file_is_sorted_and_flagged(self, tmp_path):
        path = write(tmp_path, "a.csv", "x,y\n3,30\n1,10\n2,20\n")

        dataset = create_one_d_dataset(path, 0, 1)

        assert dataset.x_values.tolist() == [1.0, 2.0, 3.0]
        assert dataset.y_values.tolist() == [10.0, 20.0, 30.0]
        assert dataset.metadata["sorted_on_import"] is True

    def test_headerless_whitespace_file_with_comments(self, tmp_path):
        path = write(tmp_path, "a.txt", "# comment\n1 10\n2 20\n3 30\n")

        dataset = create_one_d_dataset(path, 0, 1)

        assert dataset.x_label == "Column 1"
        assert dataset.metadata["has_header"] is False
        assert dataset.metadata["delimiter"] == "whitespace"

    def test_semicolon_file_with_decimal_commas(self, tmp_path):
        path = write(tmp_path, "a.csv", "x;y\n1,5;10,5\n2,5;20,5\n3,5;30,5\n")

        dataset = create_one_d_dataset(path, "x", "y")

        assert dataset.x_values.tolist() == [1.5, 2.5, 3.5]
        assert dataset.metadata["decimal_comma"] is True

    def test_explicit_labels_and_name_override_the_defaults(self, tmp_path):
        path = write(tmp_path, "a.csv", "x,y\n1,1\n2,2\n")

        dataset = create_one_d_dataset(
            path, 0, 1, dataset_name="  My run  ", x_label="Shift", y_label="Counts",
            x_unit="cm-1", y_unit="a.u.",
        )

        assert dataset.dataset_name == "My run"
        assert dataset.x_axis_text == "Shift (cm-1)"
        assert dataset.y_axis_text == "Counts (a.u.)"

    def test_blank_name_falls_back_to_the_file_name(self, tmp_path):
        path = write(tmp_path, "run7.csv", "x,y\n1,1\n2,2\n")

        assert create_one_d_dataset(path, 0, 1, dataset_name="   ").dataset_name == "run7"

    def test_repeated_x_values(self, tmp_path):
        path = write(tmp_path, "a.csv", "1,10\n2,20\n2,30\n")

        with pytest.raises(DuplicateXError):
            create_one_d_dataset(path, 0, 1)

        dataset = create_one_d_dataset(path, 0, 1, duplicate_policy=DUPLICATE_X_AVERAGE)

        assert dataset.y_values.tolist() == [10.0, 25.0]

    def test_text_in_a_data_column(self, tmp_path):
        path = write(tmp_path, "a.csv", "x,y\n1,10\n2,oops\n3,30\n")

        with pytest.raises(DataShapeError, match="Column 'y'"):
            create_one_d_dataset(path, "x", "y")

    def test_unknown_column(self, tmp_path):
        path = write(tmp_path, "a.csv", "x,y\n1,1\n2,2\n")

        with pytest.raises(KeyError):
            create_one_d_dataset(path, "x", "missing")
