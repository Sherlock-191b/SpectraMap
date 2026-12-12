# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Instrument header parsing."""

import pytest

from spectramap.core.errors import HeaderParseError
from spectramap.data.header_parser import (
    convert_header_value,
    parse_header,
    read_key_value_lines,
    validate_required_fields,
)

ALL_FIELDS = {
    "SizeX": "4", "SizeY": "3", "SizeGraph": "5", "ScanUnit": "um",
    "ScanWidth": "8.0", "ScanHeight": "1.5", "ScanOriginX": "10.0",
    "ScanOriginY": "20.0", "ScanOriginZ": "0.0", "XAxisUnit": "1/cm",
    "DataUnit": "counts",
}


class TestReadKeyValueLines:
    def test_reads_pairs_and_skips_noise(self, write_header):
        path = write_header()

        values = read_key_value_lines(path)

        assert values == ALL_FIELDS

    def test_splits_only_at_the_first_equals_sign(self, tmp_path):
        path = tmp_path / "header.txt"
        path.write_text("Note = a=b\n", encoding="utf-8")

        assert read_key_value_lines(path) == {"Note": "a=b"}

    def test_lines_without_equals_sign_are_ignored(self, tmp_path):
        path = tmp_path / "header.txt"
        path.write_text("just text\nKey = 1\n", encoding="utf-8")

        assert read_key_value_lines(path) == {"Key": "1"}

    def test_empty_key_is_an_error(self, tmp_path):
        path = tmp_path / "header.txt"
        path.write_text("= 5\n", encoding="utf-8")

        with pytest.raises(HeaderParseError):
            read_key_value_lines(path)

    def test_missing_file_is_an_error(self, tmp_path):
        with pytest.raises(HeaderParseError):
            read_key_value_lines(tmp_path / "absent.txt")

    def test_a_folder_is_not_a_header(self, tmp_path):
        with pytest.raises(HeaderParseError):
            read_key_value_lines(tmp_path)

    @pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "cp1252"])
    def test_common_instrument_encodings(self, write_header, encoding):
        path = write_header(encoding=encoding, ScanUnit="um")

        assert read_key_value_lines(path)["SizeX"] == "4"


class TestConvertHeaderValue:
    def test_integer_fields(self):
        assert convert_header_value("SizeX", " 12 ") == 12

    def test_float_fields(self):
        assert convert_header_value("ScanWidth", "1.5") == 1.5

    def test_text_fields_are_stripped(self):
        assert convert_header_value("ScanUnit", "  um ") == "um"

    @pytest.mark.parametrize("key, value", [
        ("SizeX", "abc"),
        ("SizeX", "3.5"),
        ("SizeGraph", ""),
        ("ScanWidth", "wide"),
    ])
    def test_bad_numbers_are_errors(self, key, value):
        with pytest.raises(HeaderParseError):
            convert_header_value(key, value)


class TestValidateRequiredFields:
    def test_complete_fields_pass(self):
        assert validate_required_fields(dict(ALL_FIELDS)) is True

    def test_missing_fields_are_listed_alphabetically(self):
        fields = dict(ALL_FIELDS)
        del fields["ScanUnit"]
        del fields["DataUnit"]

        with pytest.raises(HeaderParseError, match="DataUnit, ScanUnit"):
            validate_required_fields(fields)


class TestParseHeader:
    def test_valid_header(self, write_header):
        metadata = parse_header(write_header())

        assert (metadata.size_x, metadata.size_y, metadata.size_graph) == (4, 3, 5)
        assert (metadata.scan_width, metadata.scan_height) == (8.0, 1.5)
        assert (metadata.scan_origin_x, metadata.scan_origin_y) == (10.0, 20.0)
        assert metadata.scan_origin_z == 0.0
        assert (metadata.scan_unit, metadata.x_axis_unit, metadata.data_unit) == (
            "um", "1/cm", "counts",
        )
        assert metadata.expected_y_values == 60

    @pytest.mark.parametrize("field", ["SizeX", "SizeY", "SizeGraph"])
    @pytest.mark.parametrize("value", [0, -2])
    def test_sizes_must_be_positive(self, write_header, field, value):
        with pytest.raises(HeaderParseError):
            parse_header(write_header(**{field: value}))

    @pytest.mark.parametrize("field", ["ScanWidth", "ScanHeight"])
    def test_scan_size_cannot_be_negative(self, write_header, field):
        with pytest.raises(HeaderParseError):
            parse_header(write_header(**{field: -1.0}))

    def test_missing_required_field(self, write_header):
        with pytest.raises(HeaderParseError, match="SizeGraph"):
            parse_header(write_header(SizeGraph=None))

    def test_text_in_a_number_field(self, write_header):
        with pytest.raises(HeaderParseError):
            parse_header(write_header(SizeX="many"))

    def test_extra_unknown_fields_are_ignored(self, write_header):
        path = write_header()
        path.write_text(path.read_text() + "Extra = whatever\n", encoding="utf-8")

        assert parse_header(path).size_x == 4
