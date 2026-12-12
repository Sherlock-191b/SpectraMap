# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.errors import FileDetectionError
from .header_parser import parse_header
from .text_io import looks_like_text, read_text_file, try_parse_numbers

# Files larger than this are never read as candidates.
MAXIMUM_CANDIDATE_BYTES = 500_000_000

# The header must be small, and must contain at least these keys.
MAXIMUM_HEADER_BYTES = 1_000_000

_HEADER_MARKERS = {"SizeX", "SizeY", "SizeGraph", "ScanWidth", "ScanHeight"}


@dataclass
class FileDetectionResult:
    """Candidate file assignment and evidence returned by folder detection."""

    header_path: Path | None = None
    x_path: Path | None = None
    y_path: Path | None = None
    confidence: str = "Low"
    warnings: list[str] = field(default_factory=list)
    candidate_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    scanned_files: list[str] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        """Return True when header, X, and Y files were all found."""
        return bool(self.header_path and self.x_path and self.y_path)

    @property
    def has_problems(self) -> bool:
        """Return True when the folder needs the user's attention."""
        return bool(self.warnings) or not self.is_complete

    def summary_lines(self) -> list[str]:
        """Return one line per assigned file, for display."""
        return [
            f"Header: {self.header_path.name if self.header_path else '(not found)'}",
            f"X axis: {self.x_path.name if self.x_path else '(not found)'}",
            f"Y data: {self.y_path.name if self.y_path else '(not found)'}",
        ]


def _is_readable_text_file(path: Path) -> bool:
    """Return True for an ordinary, reasonably small text file."""
    try:
        if not path.is_file() or path.stat().st_size > MAXIMUM_CANDIDATE_BYTES:
            return False
    except OSError:
        return False

    return looks_like_text(path)


def _numeric_values(file_path: str | Path) -> np.ndarray | None:
    """Return the numbers in a purely numeric text file, otherwise None."""
    path = Path(file_path).expanduser()

    if not _is_readable_text_file(path):
        return None

    try:
        text = read_text_file(path, FileDetectionError, "file")
    except FileDetectionError:
        return None

    values = try_parse_numbers(text)

    if values is None or not np.all(np.isfinite(values)):
        return None

    return values


def _is_monotonic(values: np.ndarray) -> bool:
    """Return True for a strictly increasing or decreasing array."""
    if values.size < 2:
        return True

    steps = np.diff(values)

    return bool(np.all(steps > 0) or np.all(steps < 0))


def is_header_candidate(file_path: str | Path) -> bool:
    """Return True if a file contains the expected header fields."""
    path = Path(file_path).expanduser()

    try:
        if not path.is_file() or path.stat().st_size > MAXIMUM_HEADER_BYTES:
            return False
    except OSError:
        return False

    if not looks_like_text(path):
        return False

    try:
        text = read_text_file(path, FileDetectionError, "file")
    except FileDetectionError:
        return False

    found = set()

    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("\ufeff")

        if "=" in line:
            found.add(line.split("=", 1)[0].strip())

    return _HEADER_MARKERS.issubset(found)


def is_x_axis_candidate(file_path: str | Path, expected_length: int) -> bool:
    """Return True for a finite, one-dimensional, monotonic numeric axis."""
    values = _numeric_values(file_path)

    if values is None or values.size != expected_length:
        return False

    return _is_monotonic(values)


def is_y_data_candidate(file_path: str | Path, expected_length: int) -> bool:
    """Return True when numeric content has the expected flattened Y length."""
    values = _numeric_values(file_path)

    return values is not None and values.size == expected_length


def calculate_detection_confidence(result: FileDetectionResult) -> str:
    """Assign High, Medium, or Low confidence from assignment completeness."""
    if result.is_complete and not result.warnings:
        return "High"

    if result.header_path and (result.x_path or result.y_path):
        return "Medium"

    return "Low"


def _names(paths: list[Path]) -> str:
    return ", ".join(path.name for path in paths)


def _find_matches(metadata, numeric: dict[Path, np.ndarray]):
    """Return the X-axis and Y-data candidates that fit a header."""
    expected_x = metadata.size_graph
    expected_y = metadata.expected_y_values

    x_candidates = [
        path
        for path, values in numeric.items()
        if values.size == expected_x and _is_monotonic(values)
    ]

    y_candidates = [
        path for path, values in numeric.items() if values.size == expected_y
    ]

    return x_candidates, y_candidates


def detect_files(folder_path: str | Path) -> FileDetectionResult:
    """Detect the three input files from their content, not their names."""
    folder = Path(folder_path).expanduser()

    if not folder.is_dir():
        raise FileDetectionError(f"Folder does not exist: {folder}")

    files = sorted(
        (
            path
            for path in folder.iterdir()
            if path.is_file() and not path.name.startswith(".")
        ),
        key=lambda path: path.name.lower(),
    )

    result = FileDetectionResult(scanned_files=[path.name for path in files])

    text_files = [path for path in files if _is_readable_text_file(path)]
    header_candidates = [path for path in text_files if is_header_candidate(path)]

    if not header_candidates:
        result.warnings.append(
            "No header file was found. The header is a text file with "
            "SizeX, SizeY, SizeGraph, ScanWidth and ScanHeight lines."
        )
        result.confidence = calculate_detection_confidence(result)
        return result

    parsed: list[tuple[Path, object]] = []
    parse_problems: list[str] = []

    for path in header_candidates:
        try:
            parsed.append((path, parse_header(path)))
        except Exception as exc:
            parse_problems.append(f"{path.name}: {exc}")

    if not parsed:
        result.header_path = header_candidates[0]
        result.warnings.append(
            "The header file could not be read: " + "; ".join(parse_problems)
        )
        result.confidence = calculate_detection_confidence(result)
        return result

    numeric: dict[Path, np.ndarray] = {}

    for path in text_files:
        if path in header_candidates:
            continue

        values = _numeric_values(path)

        if values is not None:
            numeric[path] = values

    # With several valid headers, prefer the one that has matching data files.
    best = None
    best_score = -1

    for path, metadata in parsed:
        x_found, y_found = _find_matches(metadata, numeric)
        score = int(bool(x_found)) + int(bool(y_found))

        if score > best_score:
            best = (path, metadata, x_found, y_found)
            best_score = score

    header_path, metadata, x_candidates, y_candidates = best

    result.header_path = header_path

    if len(parsed) > 1:
        result.warnings.append(
            "Several header files were found: "
            f"{_names([path for path, _ in parsed])}. Using {header_path.name}."
        )

    if parse_problems:
        result.warnings.append(
            "Some header-like files could not be read: "
            + "; ".join(parse_problems)
        )

    expected_x = metadata.size_graph
    expected_y = metadata.expected_y_values

    for path, values in numeric.items():
        result.candidate_scores[str(path)] = {
            "x_length_match": float(values.size == expected_x),
            "y_length_match": float(values.size == expected_y),
            "monotonic": float(values.size > 1 and _is_monotonic(values)),
        }

    if len(x_candidates) == 1:
        result.x_path = x_candidates[0]
    elif x_candidates:
        result.x_path = x_candidates[0]
        result.warnings.append(
            f"Several files could be the X axis: {_names(x_candidates)}"
        )
    else:
        result.warnings.append(
            f"No X-axis file with {expected_x} values was found "
            "(the header's SizeGraph)"
        )

    if len(y_candidates) == 1:
        result.y_path = y_candidates[0]
    elif y_candidates:
        result.y_path = y_candidates[0]
        result.warnings.append(
            f"Several files could be the Y data: {_names(y_candidates)}"
        )
    else:
        result.warnings.append(
            f"No Y-data file with {expected_y} values was found "
            f"({metadata.size_x} x {metadata.size_y} x {expected_x})"
        )

    result.confidence = calculate_detection_confidence(result)

    return result