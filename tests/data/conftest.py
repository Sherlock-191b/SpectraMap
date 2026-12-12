# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Shared builders for the data-layer tests."""

import pytest

from spectramap.core.two_d_models import HeaderMetadata

HEADER_FIELDS = {
    "SizeX": "4",
    "SizeY": "3",
    "SizeGraph": "5",
    "ScanUnit": "um",
    "ScanWidth": "8.0",
    "ScanHeight": "1.5",
    "ScanOriginX": "10.0",
    "ScanOriginY": "20.0",
    "ScanOriginZ": "0.0",
    "XAxisUnit": "1/cm",
    "DataUnit": "counts",
}


def build_header_text(overrides):
    """Header text from the defaults; a value of None removes that key."""
    fields = dict(HEADER_FIELDS)

    for key, value in overrides.items():
        if value is None:
            fields.pop(key, None)
        else:
            fields[key] = str(value)

    lines = ["[Header]", "# a comment", "// another comment", ""]
    lines += [f"{key} = {value}" for key, value in fields.items()]
    return "\n".join(lines) + "\n"


@pytest.fixture
def write_header(tmp_path):
    """Write a header file; keyword arguments override single fields."""

    def write(name="scan_header.txt", encoding="utf-8", **overrides):
        path = tmp_path / name
        path.write_text(build_header_text(overrides), encoding=encoding)
        return path

    return write


@pytest.fixture
def metadata():
    """Metadata matching the default header: 4 x 3 pixels, 5 points each."""
    return HeaderMetadata(
        size_x=4, size_y=3, size_graph=5,
        scan_width=8.0, scan_height=1.5,
        scan_origin_x=10.0, scan_origin_y=20.0, scan_origin_z=0.0,
        scan_unit="um", x_axis_unit="1/cm", data_unit="counts",
    )


@pytest.fixture
def write_numbers(tmp_path):
    """Write a plain text file of numbers and return its path."""

    def write(name, text, encoding="utf-8"):
        path = tmp_path / name
        path.write_text(text, encoding=encoding)
        return path

    return write
