# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Error and edge branches of the data-folder helpers."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.data import file_detector as detector
from spectramap.data.data_validator import _y_length_message, validate_header_warnings
from spectramap.data.text_io import read_text_file


class TextIoError(Exception):
    pass


def raise_for(name, method, error):
    original = getattr(Path, method)

    def patched(self, *args, **kwargs):
        if self.name == name:
            raise error
        return original(self, *args, **kwargs)

    return patched


class TestReadTextFileErrors:
    def test_an_operating_system_error_while_reading_is_reported_with_its_cause(self, tmp_path, monkeypatch):
        path = tmp_path / "locked.txt"
        path.write_text("data", encoding="utf-8")
        monkeypatch.setattr(Path, "read_bytes", raise_for("locked.txt", "read_bytes", PermissionError("access denied")))

        with pytest.raises(TextIoError, match="Could not open the report") as caught:
            read_text_file(path, TextIoError, "report")

        assert "Operating-system error: access denied" in str(caught.value) and str(path) in str(caught.value)
        assert isinstance(caught.value.__cause__, PermissionError)

    def test_a_missing_file_and_a_folder_are_still_reported(self, tmp_path):
        with pytest.raises(TextIoError, match="does not exist"):
            read_text_file(tmp_path / "missing.txt", TextIoError, "report")
        with pytest.raises(TextIoError, match="is not a file"):
            read_text_file(tmp_path, TextIoError, "report")


class TestFileDetectorGuards:
    def test_a_file_that_cannot_be_inspected_is_not_a_text_candidate(self):
        def refuse():
            raise PermissionError("denied")

        assert detector._is_readable_text_file(SimpleNamespace(is_file=refuse)) is False

    def test_a_header_candidate_that_cannot_be_inspected_is_rejected(self, tmp_path, monkeypatch):
        path = tmp_path / "boom.txt"
        path.write_text("ScanWidth = 1", encoding="utf-8")
        monkeypatch.setattr(Path, "is_file", raise_for("boom.txt", "is_file", PermissionError("denied")))

        assert detector.is_header_candidate(path) is False

    def test_a_header_candidate_that_cannot_be_read_is_rejected(self, tmp_path, monkeypatch):
        path = tmp_path / "header.txt"
        path.write_text("ScanWidth = 1", encoding="utf-8")

        def unreadable(*args, **kwargs):
            raise detector.FileDetectionError("cannot read")

        monkeypatch.setattr(detector, "read_text_file", unreadable)

        assert detector.is_header_candidate(path) is False

    @pytest.mark.parametrize("values", [np.array([]), np.array([5.0])])
    def test_arrays_shorter_than_two_values_count_as_monotonic(self, values):
        assert detector._is_monotonic(values) is True

    @pytest.mark.parametrize("values, expected", [([1.0, 2.0, 3.0], True), ([3.0, 2.0, 1.0], True), ([1.0, 1.0, 2.0], False), ([1.0, 3.0, 2.0], False)])
    def test_strictly_increasing_or_decreasing_arrays(self, values, expected):
        assert detector._is_monotonic(np.array(values)) is expected


class TestValidatorBranches:
    def test_no_geometry_warnings_for_an_empty_scan(self):
        assert validate_header_warnings(SimpleNamespace(size_x=0, size_y=5)) == []
        assert validate_header_warnings(SimpleNamespace(size_x=5, size_y=-1)) == []

    def test_a_whole_number_of_spectra_is_described_in_pixels(self):
        metadata = SimpleNamespace(size_graph=4, pixel_count=6, size_x=3, size_y=2)

        message = _y_length_message(np.zeros(12), metadata)

        assert "Y file holds 3 spectra of 4 points" in message and "header expects 6 pixels (3 x 2)" in message
