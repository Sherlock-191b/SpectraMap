# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Build a 1D dataset from pasted or typed values (the "Paste data" option)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..core.constants import DUPLICATE_X_ERROR
from ..core.errors import DataShapeError
from ..core.one_d_models import OneDDataset
from .one_d_loader import (
    check_one_d_arrays,
    choose_delimiter,
    data_lines,
    is_numeric_row,
    split_line,
)
from .text_io import parse_numeric_cells


def split_pasted_text(text: str) -> tuple[list[str], list[str]]:
    """Split a pasted block into x cells and y cells.

    The delimiter (tab, semicolon, spaces, or comma) is detected. A first
    line that is not numeric is treated as column headings and dropped.
    Exactly two columns are required.
    """
    lines = data_lines(text)

    if not lines:
        raise DataShapeError("There are no values to import")

    delimiter, decimal_comma = choose_delimiter(lines[:20])

    rows = [split_line(line, delimiter) for line in lines]

    if not is_numeric_row(rows[0], decimal_comma):
        rows = rows[1:]

    if not rows:
        raise DataShapeError("There are no values below the column headings")

    widths = {len(row) for row in rows}

    if widths != {2}:
        found = ", ".join(str(width) for width in sorted(widths))

        raise DataShapeError(
            "Paste exactly two columns (x and y). "
            f"The pasted rows have {found} column(s)."
        )

    return [row[0] for row in rows], [row[1] for row in rows]


def create_one_d_dataset_from_cells(
    x_cells: Sequence[str],
    y_cells: Sequence[str],
    dataset_name: str = "pasted_data",
    x_label: str = "x",
    y_label: str = "y",
    x_unit: str = "",
    y_unit: str = "",
    duplicate_policy: str = DUPLICATE_X_ERROR,
) -> OneDDataset:
    """Create a dataset from the two columns of the paste grid.

    Rows where both cells are empty are ignored. Problems are reported with
    their row numbers. The data is sorted by ascending x, and repeated x
    values raise DuplicateXError unless duplicate_policy is "average".
    """
    count = max(len(x_cells), len(y_cells))

    x_all = [str(x_cells[i]).strip() if i < len(x_cells) else "" for i in range(count)]
    y_all = [str(y_cells[i]).strip() if i < len(y_cells) else "" for i in range(count)]

    kept = [
        (x, y)
        for x, y in zip(x_all, y_all)
        if x or y
    ]

    if not kept:
        raise DataShapeError("There are no values to import")

    x_text = [x for x, _ in kept]
    y_text = [y for _, y in kept]

    # A decimal comma is assumed when commas appear and dots never do.
    joined = "".join(x_text + y_text)
    decimal_comma = "," in joined and "." not in joined

    problems = []
    arrays = {}

    for name, cells in (("x", x_text), ("y", y_text)):
        try:
            arrays[name] = parse_numeric_cells(cells, name, decimal_comma)
        except ValueError as exc:
            problems.append(str(exc))

    if problems:
        raise DataShapeError(
            "The pasted data has problems:\n- " + "\n- ".join(problems)
        )

    check_one_d_arrays(arrays["x"], arrays["y"], dataset_name)

    return OneDDataset.from_arrays(
        arrays["x"],
        arrays["y"],
        duplicate_policy=duplicate_policy,
        source_path=None,
        dataset_name=str(dataset_name),
        x_label=str(x_label),
        y_label=str(y_label),
        x_unit=x_unit,
        y_unit=y_unit,
        metadata={
            "source_type": "pasted_values",
            "decimal_comma": decimal_comma,
        },
    )

def create_one_d_dataset_from_values(
    x_values,
    y_values,
    dataset_name: str = "pasted_data",
    x_label: str = "X",
    y_label: str = "Y",
    x_unit: str = "",
    y_unit: str = "",
    duplicate_policy: str = DUPLICATE_X_ERROR,
) -> OneDDataset:
    """Create a dataset from numeric arrays returned by the paste dialog."""
    x = np.asarray(x_values, dtype=float).reshape(-1)
    y = np.asarray(y_values, dtype=float).reshape(-1)

    check_one_d_arrays(x, y, dataset_name)

    return OneDDataset.from_arrays(
        x,
        y,
        duplicate_policy=duplicate_policy,
        source_path=None,
        dataset_name=str(dataset_name),
        x_label=str(x_label),
        y_label=str(y_label),
        x_unit=x_unit,
        y_unit=y_unit,
        metadata={
            "source_type": "pasted_values",
        },
    )