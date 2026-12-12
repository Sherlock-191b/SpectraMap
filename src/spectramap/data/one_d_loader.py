# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.constants import DUPLICATE_X_ERROR
from ..core.errors import DataShapeError
from ..core.one_d_models import OneDDataset
from .one_d_validator import validate_one_d_dataset
from .text_io import parse_numeric_cells, read_text_file


@dataclass
class OneDTable:
    """A generic tabular file before X/Y columns are selected."""

    source_path: Path

    column_names: list[str]

    rows: list[list[str]]

    delimiter: str

    has_header: bool

    decimal_comma: bool = False


# Tried in this order. None means "split on whitespace".
_DELIMITER_PRIORITY = ("\t", ";", None, ",")

_SAMPLE_LINE_COUNT = 20


def _read_text(file_path: str | Path) -> str:
    """Read a text data file using common scientific-data encodings."""
    return read_text_file(file_path, DataShapeError, "data file")


def data_lines(text: str) -> list[str]:
    """Return the non-empty lines, skipping # and // comment lines."""
    lines = []

    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("\ufeff")

        if not line or line.startswith(("#", "//")):
            continue

        lines.append(line)

    return lines


def split_line(line: str, delimiter: str | None) -> list[str]:
    """Split one data line into stripped cells."""
    if delimiter is None:
        return line.split()

    rows = list(csv.reader([line], delimiter=delimiter))

    return [cell.strip() for cell in rows[0]] if rows else []


def _is_number(text: str, decimal_comma: bool) -> bool:
    """Return whether one cell holds a number."""
    cell = str(text).strip()

    if not cell:
        return False

    try:
        float(cell.replace(",", ".") if decimal_comma else cell)
    except ValueError:
        return False

    return True


def is_numeric_row(values: list[str], decimal_comma: bool = False) -> bool:
    """Return whether every cell in a row is numeric."""
    return bool(values) and all(
        _is_number(value, decimal_comma) for value in values
    )


def choose_delimiter(sample_lines: list[str]) -> tuple[str | None, bool]:
    """Return (delimiter, decimal_comma) for a block of data lines.

    A delimiter is accepted when most lines split into the same number of
    columns and the cells below the first line are numbers. A decimal comma
    is only considered when the comma is not the delimiter.
    """
    fallbacks = []

    for priority, delimiter in enumerate(_DELIMITER_PRIORITY):
        rows = [split_line(line, delimiter) for line in sample_lines]
        counts = [len(row) for row in rows]
        common = max(set(counts), key=counts.count)

        if common < 2 or counts.count(common) / len(counts) < 0.8:
            continue

        body = rows[1:] if len(rows) > 1 else rows
        cells = [cell for row in body for cell in row]

        for decimal_comma in (False, True) if delimiter != "," else (False,):
            numeric = sum(_is_number(cell, decimal_comma) for cell in cells)
            fraction = numeric / max(len(cells), 1)

            if fraction >= 0.9:
                return delimiter, decimal_comma

            fallbacks.append((fraction, -priority, delimiter, decimal_comma))

    if fallbacks:
        _, _, delimiter, decimal_comma = max(
            fallbacks, key=lambda item: (item[0], item[1])
        )
        return delimiter, decimal_comma

    return None, False


def detect_delimiter(file_path: str | Path) -> str | None:
    """Detect tab, semicolon, comma, or whitespace-separated columns."""
    lines = data_lines(_read_text(file_path))

    if not lines:
        raise DataShapeError("The selected file contains no data lines")

    return choose_delimiter(lines[:_SAMPLE_LINE_COUNT])[0]


def parse_table_text(text: str, source_path: str | Path) -> OneDTable:
    """Parse the text of a table into rows and column names."""
    lines = data_lines(text)

    if not lines:
        raise DataShapeError("The selected file contains no non-empty rows")

    delimiter, decimal_comma = choose_delimiter(lines[:_SAMPLE_LINE_COUNT])

    parsed_rows = [split_line(line, delimiter) for line in lines]
    parsed_rows = [row for row in parsed_rows if row]

    if not parsed_rows:
        raise DataShapeError("Could not parse any table rows")

    first_row = parsed_rows[0]

    has_header = not is_numeric_row(first_row, decimal_comma)

    if has_header:
        column_names = [
            value.strip() if value.strip() else f"Column {index + 1}"
            for index, value in enumerate(first_row)
        ]
        rows = parsed_rows[1:]
    else:
        maximum_columns = max(len(row) for row in parsed_rows)
        column_names = [
            f"Column {index + 1}" for index in range(maximum_columns)
        ]
        rows = parsed_rows

    if not rows:
        raise DataShapeError("The selected file has no data rows")

    return OneDTable(
        source_path=Path(source_path),
        column_names=column_names,
        rows=rows,
        delimiter=delimiter if delimiter is not None else "whitespace",
        has_header=has_header,
        decimal_comma=decimal_comma,
    )


def read_text_table(file_path: str | Path) -> OneDTable:
    """Read CSV, TXT, DAT, or TSV data into an in-memory table."""
    path = Path(file_path).expanduser()

    return parse_table_text(_read_text(path), path)


def read_excel_table(file_path: str | Path) -> OneDTable:
    """Explain that Excel files must be exported first."""
    raise DataShapeError(
        "Excel files are not supported yet. "
        "Please export the sheet as CSV or TXT first."
    )


def load_table(file_path: str | Path) -> OneDTable:
    """Load a generic 1D table according to its file extension."""
    path = Path(file_path).expanduser()

    extension = path.suffix.lower()

    if extension in {".csv", ".txt", ".dat", ".tsv", ".asc"}:
        return read_text_table(path)

    if extension in {".xls", ".xlsx"}:
        return read_excel_table(path)

    raise DataShapeError(
        "Unsupported 1D data format. "
        "Supported formats are CSV, TXT, DAT, TSV, and ASC."
    )


def get_column_names(table: OneDTable) -> list[str]:
    """Return the available column names in a loaded table."""
    return list(table.column_names)


def _resolve_column_index(
    table: OneDTable,
    column_identifier: int | str,
) -> int:
    """Resolve a user-selected column name or index."""
    if isinstance(column_identifier, int):
        index = column_identifier
    else:
        try:
            index = table.column_names.index(str(column_identifier))
        except ValueError as exc:
            raise KeyError(f"Unknown column: {column_identifier}") from exc

    if not 0 <= index < len(table.column_names):
        raise IndexError(f"Column index {index} is out of range")

    return index


def get_numeric_column(
    table: OneDTable,
    column_identifier: int | str,
) -> np.ndarray:
    """Extract one selected numeric table column as a float array."""
    index = _resolve_column_index(table, column_identifier)
    name = table.column_names[index]

    cells = []

    for row_number, row in enumerate(table.rows, start=1):
        if index >= len(row):
            raise DataShapeError(
                f"Data row {row_number} has fewer columns "
                f"than required for column '{name}'"
            )

        cells.append(row[index])

    try:
        return parse_numeric_cells(cells, name, table.decimal_comma)
    except ValueError as exc:
        raise DataShapeError(str(exc)) from exc


def infer_dataset_name(file_path: str | Path) -> str:
    """Return the filename without its extension as a display name."""
    return Path(file_path).stem


def check_one_d_arrays(x_values, y_values, dataset_name: str) -> None:
    """Raise DataShapeError when the basic validation finds errors."""
    report = validate_one_d_dataset(
        x_values,
        y_values,
        dataset_name=str(dataset_name),
        minimum_points=2,
    )

    if not report.is_valid:
        raise DataShapeError(
            "The 1D data cannot be used:\n- " + "\n- ".join(report.errors)
        )


def create_one_d_dataset_from_arrays(
    x_values,
    y_values,
    dataset_name: str = "separate_xy_data",
    x_label: str = "X",
    y_label: str = "Y",
    source_path: str | Path | None = None,
    metadata: dict | None = None,
    x_unit: str = "",
    y_unit: str = "",
    duplicate_policy: str = DUPLICATE_X_ERROR,
) -> OneDDataset:
    """Create a validated 1D dataset from separate X and Y arrays.

    The data is sorted by ascending X. Repeated X values raise
    DuplicateXError unless duplicate_policy is "average".
    """
    x = np.asarray(x_values, dtype=float).reshape(-1)
    y = np.asarray(y_values, dtype=float).reshape(-1)

    check_one_d_arrays(x, y, dataset_name)

    return OneDDataset.from_arrays(
        x,
        y,
        duplicate_policy=duplicate_policy,
        source_path=(
            Path(source_path).expanduser()
            if source_path is not None
            else Path("separate_xy_import")
        ),
        dataset_name=str(dataset_name),
        x_label=str(x_label),
        y_label=str(y_label),
        x_unit=x_unit,
        y_unit=y_unit,
        metadata={
            "source_type": "separate_x_y_files",
            **dict(metadata or {}),
        },
    )


def create_one_d_dataset(
    file_path: str | Path,
    x_column: int | str,
    y_column: int | str,
    dataset_name: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    x_unit: str = "",
    y_unit: str = "",
    duplicate_policy: str = DUPLICATE_X_ERROR,
) -> OneDDataset:
    """Load selected X/Y columns and return a validated OneDDataset.

    The data is sorted by ascending X. Repeated X values raise
    DuplicateXError unless duplicate_policy is "average".
    """
    table = load_table(file_path)

    x_values = get_numeric_column(table, x_column)
    y_values = get_numeric_column(table, y_column)

    selected_name = (
        dataset_name.strip()
        if dataset_name is not None and dataset_name.strip()
        else infer_dataset_name(file_path)
    )

    check_one_d_arrays(x_values, y_values, selected_name)

    selected_x_label = (
        x_label
        if x_label
        else table.column_names[_resolve_column_index(table, x_column)]
    )

    selected_y_label = (
        y_label
        if y_label
        else table.column_names[_resolve_column_index(table, y_column)]
    )

    return OneDDataset.from_arrays(
        x_values,
        y_values,
        duplicate_policy=duplicate_policy,
        source_path=Path(file_path).expanduser(),
        dataset_name=selected_name,
        x_label=selected_x_label,
        y_label=selected_y_label,
        x_unit=x_unit,
        y_unit=y_unit,
        metadata={
            "source_type": "single_file",
            "delimiter": table.delimiter,
            "has_header": table.has_header,
            "decimal_comma": table.decimal_comma,
            "x_column": selected_x_label,
            "y_column": selected_y_label,
        },
    )