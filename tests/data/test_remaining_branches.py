# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Remaining error branches: folder detection, header parsing, table parsing, number parsing."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.core.errors import HeaderParseError
from spectramap.data import file_detector as detector
from spectramap.data import header_parser, one_d_loader, text_io
from spectramap.data.data_validator import validate_y_data
from spectramap.data.file_detector import detect_files

GOOD_HEADER = """SizeX = 2
SizeY = 2
SizeGraph = 3
ScanUnit = um
ScanWidth = 10
ScanHeight = 10
ScanOriginX = 0
ScanOriginY = 0
ScanOriginZ = 0
XAxisUnit = 1/cm
DataUnit = counts
"""
BAD_HEADER = GOOD_HEADER.replace("SizeX = 2", "SizeX = abc")
X_AXIS = "100 200 300\n"
Y_DATA = " ".join(str(value) for value in range(12)) + "\n"


def folder_with(tmp_path, **files):
    for name, content in files.items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    return tmp_path


def as_tuple(item):
    return tuple(item) if isinstance(item, tuple) else dataclasses.astuple(item)


class TestValidateYDataMessages:
    metadata = SimpleNamespace(expected_y_values=4, size_graph=2, pixel_count=2, size_x=2, size_y=1)

    def numeric_message(self, values):
        return as_tuple(validate_y_data(values, self.metadata)[1])[2]

    def test_text_values_are_not_numbers(self):
        assert self.numeric_message(np.array(["a", "b", "c", "d"])) == "Y-data contains values that are not numbers"

    def test_a_two_dimensional_array_is_not_a_flat_series(self):
        assert self.numeric_message(np.ones((2, 2))) == "Y-data contains values that are not numbers"

    def test_non_finite_numbers_are_counted(self):
        assert self.numeric_message(np.array([1.0, np.nan, np.inf, 4.0])) == "Y-data contains 2 values that are not finite"

    def test_finite_numbers_pass(self):
        items = [as_tuple(item) for item in validate_y_data(np.arange(4.0), self.metadata)]

        assert all(item[1] for item in items) and items[1][2] == "Y-data values are finite numeric values"


class TestDetectFilesProblems:
    def test_a_header_that_cannot_be_parsed_is_reported_and_kept(self, tmp_path):
        folder_with(tmp_path, **{"header.txt": BAD_HEADER, "axis.txt": X_AXIS})

        result = detect_files(tmp_path)

        assert result.header_path.name == "header.txt" and result.x_path is None and result.y_path is None
        assert result.warnings[0].startswith("The header file could not be read: header.txt: ")
        assert "Invalid integer for SizeX" in result.warnings[0] and result.confidence == "Low"

    def test_an_unreadable_extra_header_becomes_a_warning_but_does_not_block_detection(self, tmp_path):
        folder_with(tmp_path, **{"good_header.txt": GOOD_HEADER, "old_header.txt": BAD_HEADER, "x.txt": X_AXIS, "y.txt": Y_DATA})

        result = detect_files(tmp_path)

        assert result.header_path.name == "good_header.txt" and result.x_path.name == "x.txt" and result.y_path.name == "y.txt"
        assert any(w.startswith("Some header-like files could not be read: old_header.txt: ") for w in result.warnings)
        assert not any("Several header files" in w for w in result.warnings) and result.confidence == "Medium"

    def test_two_equally_good_axes_are_both_named_and_the_first_is_used(self, tmp_path):
        folder_with(tmp_path, **{"header.txt": GOOD_HEADER, "x1.txt": X_AXIS, "x2.txt": "1 2 3\n", "y.txt": Y_DATA})

        result = detect_files(tmp_path)

        assert result.x_path.name == "x1.txt" and result.y_path.name == "y.txt"
        assert "Several files could be the X axis: x1.txt, x2.txt" in result.warnings and result.confidence == "Medium"

    def test_a_binary_file_is_never_taken_for_a_header(self, tmp_path):
        path = tmp_path / "binary.dat"
        path.write_bytes(bytes([1, 2, 3, 4, 5, 6, 7, 8]) * 100)

        assert detector.is_header_candidate(path) is False

    def test_a_numeric_file_that_cannot_be_read_is_not_numeric(self, tmp_path, monkeypatch):
        path = tmp_path / "numbers.txt"
        path.write_text("1 2 3", encoding="utf-8")

        def unreadable(*args, **kwargs):
            raise detector.FileDetectionError("cannot read")

        monkeypatch.setattr(detector, "read_text_file", unreadable)

        assert detector._numeric_values(path) is None


class TestParseHeaderErrors:
    @pytest.fixture
    def header(self, tmp_path):
        path = tmp_path / "header.txt"
        path.write_text(GOOD_HEADER, encoding="utf-8")
        return path

    def test_a_complete_header_parses(self, header):
        metadata = header_parser.parse_header(header)

        assert (metadata.size_x, metadata.size_y, metadata.size_graph) == (2, 2, 3)

    @pytest.mark.parametrize("error", [KeyError("x"), TypeError("x"), ValueError("x")])
    def test_a_metadata_object_that_rejects_the_values_gives_a_header_error(self, header, monkeypatch, error):
        def refuse(**values):
            raise error

        monkeypatch.setattr(header_parser, "HeaderMetadata", refuse)

        with pytest.raises(HeaderParseError, match="Invalid values in header file") as caught:
            header_parser.parse_header(header)

        assert str(header) in str(caught.value) and caught.value.__cause__ is error


class TestTableAndNumberParsing:
    def test_a_table_with_no_parsable_rows(self, monkeypatch):
        monkeypatch.setattr(one_d_loader, "split_line", lambda line, delimiter: [])

        with pytest.raises(one_d_loader.DataShapeError, match="Could not parse any table rows"):
            one_d_loader.parse_table_text("1 2\n3 4\n", "table.txt")

    def test_empty_text_has_no_rows(self):
        with pytest.raises(one_d_loader.DataShapeError, match="no non-empty rows"):
            one_d_loader.parse_table_text("\n  \n", "table.txt")

    def test_numbers_are_split_on_commas_semicolons_and_spaces(self):
        assert text_io.parse_numbers("1, 2;3 4\n5").tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]

    def test_the_first_bad_value_is_named(self):
        with pytest.raises(ValueError, match=r"'x' \(value number 3\) is not a number"):
            text_io.parse_numbers("1 2 x 4 y")

    def test_no_values(self):
        with pytest.raises(ValueError, match="No numeric values were found"):
            text_io.parse_numbers(" , ; ")

    def test_an_unexplained_conversion_error_is_passed_on_unchanged(self, monkeypatch):
        def failing_array(*args, **kwargs):
            raise ValueError("array conversion failed")

        monkeypatch.setattr(text_io, "np", SimpleNamespace(array=failing_array))

        with pytest.raises(ValueError, match="array conversion failed"):
            text_io.parse_numbers("1 2 3")
