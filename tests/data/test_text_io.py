# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Shared text decoding and number parsing."""

import numpy as np
import pytest

from spectramap.core.errors import DataShapeError
from spectramap.data.text_io import (
    MAXIMUM_REPORTED_PROBLEMS,
    decode_text,
    looks_like_text,
    parse_numbers,
    parse_numeric_cells,
    read_text_file,
    try_parse_numbers,
)


class TestDecodeText:
    def test_plain_utf8(self):
        assert decode_text("1 2 3".encode("utf-8")) == "1 2 3"

    def test_utf8_byte_order_mark_is_removed(self):
        assert decode_text(b"\xef\xbb\xbf1 2 3") == "1 2 3"

    def test_utf16_with_byte_order_mark(self):
        assert decode_text("1 2 3\n".encode("utf-16")) == "1 2 3\n"

    def test_utf16_little_endian_without_a_mark(self):
        assert decode_text("1 2 3\n4 5 6\n".encode("utf-16-le")) == "1 2 3\n4 5 6\n"

    def test_utf16_big_endian_without_a_mark(self):
        assert decode_text("1 2 3\n4 5 6\n".encode("utf-16-be")) == "1 2 3\n4 5 6\n"

    def test_windows_1252_text(self):
        assert decode_text("caf\u00e9".encode("cp1252")) == "caf\u00e9"

    def test_bytes_undefined_in_cp1252_still_decode(self):
        assert isinstance(decode_text(b"a\x81b"), str)

    def test_empty_input(self):
        assert decode_text(b"") == ""


class TestReadTextFile:
    def test_reads_and_decodes(self, tmp_path):
        path = tmp_path / "data.txt"
        path.write_text("1 2 3", encoding="utf-8")

        assert read_text_file(path, DataShapeError) == "1 2 3"

    def test_missing_file_uses_the_given_error_and_description(self, tmp_path):
        with pytest.raises(DataShapeError, match="header file does not exist"):
            read_text_file(tmp_path / "absent.txt", DataShapeError, "header file")

    def test_folder_is_not_a_file(self, tmp_path):
        with pytest.raises(DataShapeError, match="is not a file"):
            read_text_file(tmp_path, DataShapeError)

    def test_error_class_is_the_callers_choice(self, tmp_path):
        with pytest.raises(KeyError):
            read_text_file(tmp_path / "absent.txt", KeyError)


class TestLooksLikeText:
    def test_plain_text(self, tmp_path):
        path = tmp_path / "a.txt"
        path.write_text("1 2 3\n4 5 6\n")

        assert looks_like_text(path)

    def test_utf16_text(self, tmp_path):
        path = tmp_path / "a.txt"
        path.write_text("1 2 3\n", encoding="utf-16")

        assert looks_like_text(path)

    def test_binary_data_with_nulls(self, tmp_path):
        path = tmp_path / "a.bin"
        path.write_bytes(bytes([0, 1, 2, 3, 4, 0, 5, 6]) * 50)

        assert not looks_like_text(path)

    def test_binary_data_with_control_characters(self, tmp_path):
        path = tmp_path / "a.bin"
        path.write_bytes(bytes([1, 2, 3, 4, 5, 6, 7, 8]) * 50)

        assert not looks_like_text(path)

    def test_empty_file(self, tmp_path):
        path = tmp_path / "a.txt"
        path.write_bytes(b"")

        assert not looks_like_text(path)

    def test_missing_file(self, tmp_path):
        assert not looks_like_text(tmp_path / "absent.txt")


class TestParseNumbers:
    def test_all_the_separators(self):
        assert parse_numbers("1 2,3;4\n5\t6").tolist() == [1, 2, 3, 4, 5, 6]

    def test_signs_and_exponents(self):
        assert parse_numbers("-1.5 2e3 +4").tolist() == [-1.5, 2000.0, 4.0]

    def test_returns_a_float_array(self):
        assert parse_numbers("1 2").dtype == float

    @pytest.mark.parametrize("text", ["", "   \n  ", ",;"])
    def test_no_numbers(self, text):
        with pytest.raises(ValueError, match="No numeric"):
            parse_numbers(text)

    def test_the_first_bad_value_is_named(self):
        with pytest.raises(ValueError, match=r"'abc' \(value number 3\)"):
            parse_numbers("1 2 abc 4 xyz")


class TestTryParseNumbers:
    def test_numbers(self):
        assert try_parse_numbers("1 2 3").tolist() == [1, 2, 3]

    @pytest.mark.parametrize("text", ["", "hello", "1 2 x"])
    def test_not_purely_numeric(self, text):
        assert try_parse_numbers(text) is None


class TestParseNumericCells:
    def test_plain_cells(self):
        assert parse_numeric_cells(["1", " 2.5 ", "-3"], "x").tolist() == [1.0, 2.5, -3.0]

    def test_decimal_comma(self):
        values = parse_numeric_cells(["1,5", "2,25"], "x", decimal_comma=True)

        assert values.tolist() == [1.5, 2.25]

    def test_returns_a_float_array(self):
        assert parse_numeric_cells(["1"], "x").dtype == float

    def test_empty_cell_is_reported_with_its_row(self):
        with pytest.raises(ValueError, match="row 2 is empty"):
            parse_numeric_cells(["1", "", "3"], "x")

    def test_bad_cell_names_the_column_row_and_text(self):
        with pytest.raises(ValueError, match=r"Column 'intensity'.*row 2: 'abc' is not a number"):
            parse_numeric_cells(["1", "abc"], "intensity")

    @pytest.mark.parametrize("cell", ["inf", "-inf", "nan"])
    def test_non_finite_values(self, cell):
        with pytest.raises(ValueError, match="not finite"):
            parse_numeric_cells(["1", cell], "x")

    def test_long_problem_lists_are_shortened(self):
        cells = ["bad"] * (MAXIMUM_REPORTED_PROBLEMS + 3)

        with pytest.raises(ValueError, match="and 3 more"):
            parse_numeric_cells(cells, "x")

    def test_accepts_any_iterable(self):
        assert parse_numeric_cells(iter(["1", "2"]), "x").tolist() == [1.0, 2.0]

    def test_no_cells(self):
        assert parse_numeric_cells([], "x").size == 0
