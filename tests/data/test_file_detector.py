# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Finding the header, X and Y files in a folder from their content."""

import numpy as np
import pytest

from spectramap.core.errors import FileDetectionError
from spectramap.data.file_detector import (
    FileDetectionResult,
    calculate_detection_confidence,
    detect_files,
    is_header_candidate,
    is_x_axis_candidate,
    is_y_data_candidate,
)

HEADER = """[Header]
SizeX = 4
SizeY = 3
SizeGraph = 5
ScanUnit = um
ScanWidth = 8.0
ScanHeight = 1.5
ScanOriginX = 10.0
ScanOriginY = 20.0
ScanOriginZ = 0.0
XAxisUnit = 1/cm
DataUnit = counts
"""

X_TEXT = "\n".join(str(v) for v in np.linspace(100, 500, 5))
Y_TEXT = "\n".join(str(v) for v in range(60))


def write(folder, name, text):
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def scan_folder(tmp_path):
    """A folder with deliberately misleading file names."""
    header = write(tmp_path, "numbers.txt", HEADER)
    x_axis = write(tmp_path, "header.txt", X_TEXT)
    y_data = write(tmp_path, "axis.dat", Y_TEXT)
    return tmp_path, header, x_axis, y_data


class TestIsHeaderCandidate:
    def test_real_header(self, tmp_path):
        assert is_header_candidate(write(tmp_path, "h.txt", HEADER))

    def test_numeric_file_is_not_a_header(self, tmp_path):
        assert not is_header_candidate(write(tmp_path, "x.txt", X_TEXT))

    def test_header_missing_a_required_key(self, tmp_path):
        text = HEADER.replace("SizeGraph = 5\n", "")

        assert not is_header_candidate(write(tmp_path, "h.txt", text))

    def test_missing_file_and_folder(self, tmp_path):
        assert not is_header_candidate(tmp_path / "absent.txt")
        assert not is_header_candidate(tmp_path)


class TestIsXAxisCandidate:
    def test_increasing_axis(self, tmp_path):
        assert is_x_axis_candidate(write(tmp_path, "x.txt", X_TEXT), 5)

    def test_decreasing_axis(self, tmp_path):
        path = write(tmp_path, "x.txt", "5\n4\n3\n2\n1\n")

        assert is_x_axis_candidate(path, 5)

    def test_wrong_length(self, tmp_path):
        assert not is_x_axis_candidate(write(tmp_path, "x.txt", X_TEXT), 6)

    def test_not_monotonic(self, tmp_path):
        path = write(tmp_path, "x.txt", "1\n3\n2\n4\n5\n")

        assert not is_x_axis_candidate(path, 5)

    def test_text_file(self, tmp_path):
        assert not is_x_axis_candidate(write(tmp_path, "x.txt", "hello"), 5)


class TestIsYDataCandidate:
    def test_right_length(self, tmp_path):
        assert is_y_data_candidate(write(tmp_path, "y.txt", Y_TEXT), 60)

    def test_wrong_length(self, tmp_path):
        assert not is_y_data_candidate(write(tmp_path, "y.txt", Y_TEXT), 59)

    def test_missing_file(self, tmp_path):
        assert not is_y_data_candidate(tmp_path / "absent.txt", 60)


class TestConfidence:
    def test_all_three_files_and_no_warnings(self, tmp_path):
        result = FileDetectionResult(tmp_path / "h", tmp_path / "x", tmp_path / "y")

        assert calculate_detection_confidence(result) == "High"

    def test_all_three_files_but_a_warning(self, tmp_path):
        result = FileDetectionResult(
            tmp_path / "h", tmp_path / "x", tmp_path / "y", warnings=["Multiple"]
        )

        assert calculate_detection_confidence(result) == "Medium"

    def test_header_and_one_data_file(self, tmp_path):
        result = FileDetectionResult(tmp_path / "h", x_path=tmp_path / "x")

        assert calculate_detection_confidence(result) == "Medium"

    def test_header_only_or_nothing(self, tmp_path):
        assert calculate_detection_confidence(FileDetectionResult(tmp_path / "h")) == "Low"
        assert calculate_detection_confidence(FileDetectionResult()) == "Low"


class TestDetectFiles:
    def test_uses_content_not_file_names(self, scan_folder):
        folder, header, x_axis, y_data = scan_folder

        result = detect_files(folder)

        assert result.header_path == header
        assert result.x_path == x_axis
        assert result.y_path == y_data
        assert result.confidence == "High"
        assert result.warnings == []

    def test_accepts_a_string_path(self, scan_folder):
        folder, header, _, _ = scan_folder

        assert detect_files(str(folder)).header_path == header

    def test_missing_folder(self, tmp_path):
        with pytest.raises(FileDetectionError):
            detect_files(tmp_path / "absent")

    def test_empty_folder(self, tmp_path):
        result = detect_files(tmp_path)

        assert result.header_path is None
        assert result.confidence == "Low"
        assert any("header" in message.lower() for message in result.warnings)

    def test_missing_y_file(self, tmp_path):
        write(tmp_path, "h.txt", HEADER)
        x_axis = write(tmp_path, "x.txt", X_TEXT)

        result = detect_files(tmp_path)

        assert result.x_path == x_axis
        assert result.y_path is None
        assert result.confidence == "Medium"
        assert any("Y-data" in message for message in result.warnings)

    def test_x_axis_that_is_not_monotonic_is_not_assigned(self, tmp_path):
        write(tmp_path, "h.txt", HEADER)
        write(tmp_path, "x.txt", "1\n3\n2\n4\n5\n")
        write(tmp_path, "y.txt", Y_TEXT)

        result = detect_files(tmp_path)

        assert result.x_path is None
        assert result.y_path is not None

    def test_two_headers_give_a_warning(self, scan_folder):
        folder, _, _, _ = scan_folder
        write(folder, "second_header.txt", HEADER)

        result = detect_files(folder)

        assert result.warnings, "no warning at all for two header files"
        assert result.confidence != "High"

    def test_two_matching_y_files_give_a_warning(self, scan_folder):
        folder, _, _, _ = scan_folder
        write(folder, "another_y.txt", Y_TEXT)

        result = detect_files(folder)

        assert result.y_path is not None
        assert result.warnings, "no warning at all for two Y-data files"

    def test_candidate_scores_describe_each_numeric_file(self, scan_folder):
        folder, _, x_axis, y_data = scan_folder

        scores = detect_files(folder).candidate_scores

        assert scores[str(x_axis)]["x_length_match"] == 1.0
        assert scores[str(x_axis)]["monotonic"] == 1.0
        assert scores[str(y_data)]["y_length_match"] == 1.0

    def test_unrelated_text_files_are_ignored(self, scan_folder):
        folder, header, x_axis, y_data = scan_folder
        write(folder, "notes.txt", "remember to calibrate")

        result = detect_files(folder)

        assert (result.header_path, result.x_path, result.y_path) == (header, x_axis, y_data)


class TestResultHelpers:
    """Written from the current signatures (properties is_complete, has_problems)."""

    def test_complete_result(self, tmp_path):
        result = FileDetectionResult(tmp_path / "h", tmp_path / "x", tmp_path / "y")

        assert result.is_complete
        assert not result.has_problems

    def test_incomplete_result_has_problems(self, tmp_path):
        result = FileDetectionResult(tmp_path / "h")

        assert not result.is_complete
        assert result.has_problems

    def test_warning_is_a_problem(self, tmp_path):
        result = FileDetectionResult(
            tmp_path / "h", tmp_path / "x", tmp_path / "y", warnings=["odd"]
        )

        assert result.has_problems

    def test_summary_has_one_line_per_file_role(self, tmp_path):
        result = FileDetectionResult(tmp_path / "head.txt", tmp_path / "xs.txt")

        lines = result.summary_lines()

        assert len(lines) == 3
        assert "head.txt" in lines[0]
        assert "xs.txt" in lines[1]
        assert "not found" in lines[2]
