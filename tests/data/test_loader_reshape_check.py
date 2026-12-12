# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Reshape check of the complete dataset loader."""

import numpy as np
import pytest

from spectramap.data import data_loader

HEADER = """SizeX = 2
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


def test_a_reshape_that_does_not_match_the_header_is_refused(tmp_path, monkeypatch):
    header, x_axis, y_data = tmp_path / "header.txt", tmp_path / "x.txt", tmp_path / "y.txt"
    header.write_text(HEADER, encoding="utf-8")
    x_axis.write_text("100 200 300\n", encoding="utf-8")
    y_data.write_text(" ".join(str(v) for v in range(12)) + "\n", encoding="utf-8")
    monkeypatch.setattr(data_loader, "reshape_y_data", lambda values, metadata, ordering: np.zeros((1, 2, 4)))

    with pytest.raises(data_loader.DataShapeError, match=r"Reshaped spectral-data shape is \(1, 2, 4\); expected \(2, 2, 3\)"):
        data_loader.load_complete_dataset(header, x_axis, y_data)
