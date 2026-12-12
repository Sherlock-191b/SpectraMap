# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from pathlib import Path

from ..core.errors import HeaderParseError
from ..core.two_d_models import HeaderMetadata
from .text_io import read_text_file

_INT_FIELDS = {"SizeX", "SizeY", "SizeGraph"}
_FLOAT_FIELDS = {
    "ScanWidth", "ScanHeight", "ScanOriginX", "ScanOriginY", "ScanOriginZ"
}
_REQUIRED_FIELDS = {
    "SizeX", "SizeY", "SizeGraph", "ScanUnit", "ScanWidth", "ScanHeight",
    "ScanOriginX", "ScanOriginY", "ScanOriginZ", "XAxisUnit", "DataUnit",
}


def read_key_value_lines(file_path: str | Path) -> dict[str, str]:
    """Read key-value pairs from an instrument header file."""
    path = Path(file_path).expanduser()

    text = read_text_file(path, HeaderParseError, "header file")

    values: dict[str, str] = {}

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip().lstrip("\ufeff")

        # Ignore empty lines, comments, section names such as [Header],
        # and lines that are not key-value lines.
        if not line or line.startswith(("//", "#")):
            continue

        if line.startswith("[") and line.endswith("]"):
            continue

        if "=" not in line:
            continue

        key, raw_value = line.split("=", 1)

        key = key.strip()
        value = raw_value.strip()

        if not key:
            raise HeaderParseError(
                f"Empty header key on line {line_number}:\n{raw_line}"
            )

        values[key] = value

    return values


def convert_header_value(key: str, raw_value: str):
    """Convert a raw header value to int, float, or cleaned string."""
    value = raw_value.strip()

    if key in _INT_FIELDS:
        try:
            return int(value)
        except ValueError as exc:
            raise HeaderParseError(
                f"Invalid integer for {key}: {raw_value!r}"
            ) from exc

    if key in _FLOAT_FIELDS:
        try:
            return float(value)
        except ValueError as exc:
            raise HeaderParseError(
                f"Invalid number for {key}: {raw_value!r}"
            ) from exc

    return value


def validate_required_fields(raw_fields: dict[str, str]) -> bool:
    """Validate that all fields required to construct HeaderMetadata exist."""
    missing = sorted(_REQUIRED_FIELDS - raw_fields.keys())

    if missing:
        raise HeaderParseError(
            f"Missing required header fields: {', '.join(missing)}"
        )

    return True


def parse_header(file_path: str | Path) -> HeaderMetadata:
    """Parse an instrument header and return HeaderMetadata."""
    path = Path(file_path).expanduser()

    raw_fields = read_key_value_lines(path)
    validate_required_fields(raw_fields)

    values = {
        key: convert_header_value(key, raw_value)
        for key, raw_value in raw_fields.items()
    }

    try:
        metadata = HeaderMetadata(
            size_x=values["SizeX"],
            size_y=values["SizeY"],
            size_graph=values["SizeGraph"],
            scan_unit=values["ScanUnit"],
            scan_width=values["ScanWidth"],
            scan_height=values["ScanHeight"],
            scan_origin_x=values["ScanOriginX"],
            scan_origin_y=values["ScanOriginY"],
            scan_origin_z=values["ScanOriginZ"],
            x_axis_unit=values["XAxisUnit"],
            data_unit=values["DataUnit"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise HeaderParseError(
            f"Invalid values in header file:\n{path}"
        ) from exc

    if metadata.size_x <= 0:
        raise HeaderParseError("SizeX must be greater than zero")

    if metadata.size_y <= 0:
        raise HeaderParseError("SizeY must be greater than zero")

    if metadata.size_graph <= 0:
        raise HeaderParseError("SizeGraph must be greater than zero")

    if metadata.scan_width < 0:
        raise HeaderParseError("ScanWidth cannot be negative")

    if metadata.scan_height < 0:
        raise HeaderParseError("ScanHeight cannot be negative")

    return metadata