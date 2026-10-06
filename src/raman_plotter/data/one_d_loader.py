import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.one_d_data_models import (
    OneDDataset,
)
from ..core.errors import DataShapeError
from .one_d_validator import (
    validate_one_d_dataset,
)


@dataclass
class OneDTable:
    """Represent a generic tabular file before X/Y columns are selected."""

    source_path: Path

    column_names: list[str]

    rows: list[list[str]]

    delimiter: str

    has_header: bool


def _read_text(
    file_path: str | Path,
) -> str:
    """Read a text data file using common scientific-data encodings."""
    path = Path(file_path).expanduser()

    if not path.exists():
        raise DataShapeError(
            f"Data file does not exist:\n{path}"
        )

    if not path.is_file():
        raise DataShapeError(
            f"Selected data path is not a file:\n{path}"
        )

    encodings = [
        "utf-8-sig",
        "utf-16",
        "utf-16-le",
        "utf-16-be",
        "cp1252",
        "latin-1",
    ]

    last_error = None

    for encoding in encodings:
        try:
            return path.read_text(
                encoding=encoding
            )

        except (
            UnicodeDecodeError,
            OSError,
        ) as error:
            last_error = error

    raise DataShapeError(
        f"Could not read text data file:\n{path}"
    ) from last_error


def detect_delimiter(
    file_path: str | Path,
) -> str | None:
    """Detect comma, tab, semicolon, or whitespace-separated columns."""
    text = _read_text(
        file_path
    )

    sample_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ][:20]

    if not sample_lines:
        raise DataShapeError(
            "The selected file contains no data lines"
        )

    candidates = [
        ",",
        "\t",
        ";",
    ]

    scores = {
        delimiter: sum(
            line.count(delimiter)
            for line in sample_lines
        )
        for delimiter in candidates
    }

    best_delimiter = max(
        scores,
        key=scores.get,
    )

    if scores[best_delimiter] > 0:
        return best_delimiter

    return None


def _is_numeric_row(
    values: list[str],
) -> bool:
    """Return whether every non-empty table value is numeric."""
    if not values:
        return False

    try:
        for value in values:
            if not str(value).strip():
                return False

            float(
                str(value).strip()
            )

        return True

    except ValueError:
        return False


def _split_whitespace_row(
    line: str,
) -> list[str]:
    """Split one whitespace-separated data row."""
    return line.split()


def read_text_table(
    file_path: str | Path,
) -> OneDTable:
    """Read CSV, TXT, DAT, or TSV data into an in-memory table."""
    path = Path(file_path).expanduser()

    text = _read_text(
        path
    )

    delimiter = detect_delimiter(
        path
    )

    raw_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if not raw_lines:
        raise DataShapeError(
            "The selected file contains no non-empty rows"
        )

    if delimiter is None:
        parsed_rows = [
            _split_whitespace_row(
                line
            )
            for line in raw_lines
        ]

    else:
        reader = csv.reader(
            raw_lines,
            delimiter=delimiter,
        )

        parsed_rows = [
            [
                value.strip()
                for value in row
            ]
            for row in reader
            if row
        ]

    if not parsed_rows:
        raise DataShapeError(
            "Could not parse any table rows"
        )

    first_row = parsed_rows[0]

    has_header = not _is_numeric_row(
        first_row
    )

    if has_header:
        column_names = [
            value.strip()
            if value.strip()
            else f"Column {index + 1}"
            for index, value in enumerate(
                first_row
            )
        ]

        rows = parsed_rows[1:]

    else:
        maximum_columns = max(
            len(row)
            for row in parsed_rows
        )

        column_names = [
            f"Column {index + 1}"
            for index in range(
                maximum_columns
            )
        ]

        rows = parsed_rows

    if not rows:
        raise DataShapeError(
            "The selected file has no data rows"
        )

    return OneDTable(
        source_path=path,
        column_names=column_names,
        rows=rows,
        delimiter=(
            delimiter
            if delimiter is not None
            else "whitespace"
        ),
        has_header=has_header,
    )


def read_excel_table(
    file_path: str | Path,
) -> OneDTable:
    """Raise a clear message until Excel import is implemented."""
    raise NotImplementedError(
        "Excel import is planned but not yet implemented. "
        "Please export the spreadsheet as CSV or TXT first."
    )


def load_table(
    file_path: str | Path,
) -> OneDTable:
    """Load a generic 1D table according to its file extension."""
    path = Path(file_path).expanduser()

    extension = path.suffix.lower()

    if extension in {
        ".csv",
        ".txt",
        ".dat",
        ".tsv",
    }:
        return read_text_table(
            path
        )

    if extension in {
        ".xls",
        ".xlsx",
    }:
        return read_excel_table(
            path
        )

    raise DataShapeError(
        "Unsupported 1D data format. "
        "Supported formats are CSV, TXT, DAT, and TSV."
    )


def get_column_names(
    table: OneDTable,
) -> list[str]:
    """Return the available column names in a loaded table."""
    return list(
        table.column_names
    )


def _resolve_column_index(
    table: OneDTable,
    column_identifier: int | str,
) -> int:
    """Resolve a user-selected column name or index."""
    if isinstance(
        column_identifier,
        int,
    ):
        index = column_identifier

    else:
        try:
            index = table.column_names.index(
                str(column_identifier)
            )

        except ValueError as exc:
            raise KeyError(
                f"Unknown column: {column_identifier}"
            ) from exc

    if not (
        0 <= index
        < len(table.column_names)
    ):
        raise IndexError(
            f"Column index {index} is out of range"
        )

    return index


def get_numeric_column(
    table: OneDTable,
    column_identifier: int | str,
) -> np.ndarray:
    """Extract one selected numeric table column as a float array."""
    index = _resolve_column_index(
        table,
        column_identifier,
    )

    values = []

    for row_number, row in enumerate(
        table.rows,
        start=1,
    ):
        if index >= len(row):
            raise DataShapeError(
                f"Row {row_number} has fewer columns "
                f"than required for column "
                f"'{table.column_names[index]}'"
            )

        raw_value = row[index].strip()

        if not raw_value:
            raise DataShapeError(
                f"Blank value in row {row_number}, "
                f"column '{table.column_names[index]}'"
            )

        try:
            values.append(
                float(raw_value)
            )

        except ValueError as exc:
            raise DataShapeError(
                f"Non-numeric value '{raw_value}' "
                f"in row {row_number}, column "
                f"'{table.column_names[index]}'"
            ) from exc

    column = np.asarray(
        values,
        dtype=float,
    )

    if not np.all(
        np.isfinite(column)
    ):
        raise DataShapeError(
            f"Column '{table.column_names[index]}' "
            "contains non-finite values"
        )

    return column


def infer_dataset_name(
    file_path: str | Path,
) -> str:
    """Return the filename without its extension as a display name."""
    return Path(
        file_path
    ).stem

def create_one_d_dataset_from_arrays(
    x_values,
    y_values,
    dataset_name: str = "separate_xy_data",
    x_label: str = "X",
    y_label: str = "Y",
    source_path: str | Path | None = None,
    metadata: dict | None = None,
) -> OneDDataset:
    """Create a validated 1D dataset from separated X and Y arrays."""
    x = np.asarray(
        x_values,
        dtype=float,
    ).reshape(-1)

    y = np.asarray(
        y_values,
        dtype=float,
    ).reshape(-1)

    report = validate_one_d_dataset(
        x,
        y,
        dataset_name=str(
            dataset_name
        ),
        minimum_points=2,
    )

    if not report.is_valid:
        raise DataShapeError(
            "1D dataset validation failed: "
            + "; ".join(
                report.errors
            )
        )

    return OneDDataset(
        x_values=x,
        y_values=y,
        source_path=(
            Path(
                source_path
            ).expanduser()
            if source_path is not None
            else Path(
                "separate_xy_import"
            )
        ),
        dataset_name=str(
            dataset_name
        ),
        x_label=str(
            x_label
        ),
        y_label=str(
            y_label
        ),
        x_unit="",
        y_unit="",
        metadata={
            "source_type": "separate_x_y_files",
            **dict(
                metadata or {}
            ),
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
) -> OneDDataset:
    """Load selected X/Y columns and return a validated OneDDataset."""
    table = load_table(
        file_path
    )

    x_values = get_numeric_column(
        table,
        x_column,
    )

    y_values = get_numeric_column(
        table,
        y_column,
    )

    selected_name = (
        dataset_name.strip()
        if dataset_name is not None
        and dataset_name.strip()
        else infer_dataset_name(
            file_path
        )
    )

    report = validate_one_d_dataset(
        x_values,
        y_values,
        dataset_name=selected_name,
        minimum_points=2,
    )

    if not report.is_valid:
        raise DataShapeError(
            "1D dataset validation failed: "
            + "; ".join(
                report.errors
            )
        )

    selected_x_label = (
        x_label
        if x_label
        else table.column_names[
            _resolve_column_index(
                table,
                x_column,
            )
        ]
    )

    selected_y_label = (
        y_label
        if y_label
        else table.column_names[
            _resolve_column_index(
                table,
                y_column,
            )
        ]
    )

    return OneDDataset(
        x_values=x_values,
        y_values=y_values,

        source_path=Path(
            file_path
        ).expanduser(),

        dataset_name=selected_name,

        x_label=selected_x_label,
        y_label=selected_y_label,

        x_unit=x_unit,
        y_unit=y_unit,

        metadata={
            "delimiter": table.delimiter,
            "has_header": table.has_header,
            "x_column": selected_x_label,
            "y_column": selected_y_label,
        },
    )