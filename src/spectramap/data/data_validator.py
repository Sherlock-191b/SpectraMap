# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from dataclasses import dataclass, field

import numpy as np

from ..core.two_d_models import HeaderMetadata


@dataclass
class ValidationItem:
    """Result of one validation check."""

    name: str
    valid: bool
    message: str
    severity: str = "error"


@dataclass
class DatasetValidationReport:
    """Combined validation result shown by Window 1."""

    is_valid: bool
    header_readable: bool
    x_length_valid: bool
    y_length_valid: bool
    dimensions_compatible: bool
    x_monotonic: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    items: list[ValidationItem] = field(default_factory=list)


def validate_header(metadata: HeaderMetadata) -> ValidationItem:
    """Validate dimensions and physical scan sizes in metadata."""
    valid = True
    messages: list[str] = []

    if (
        metadata.size_x <= 0
        or metadata.size_y <= 0
        or metadata.size_graph <= 0
    ):
        valid = False
        messages.append("SizeX, SizeY, and SizeGraph must be positive")

    if metadata.scan_width < 0 or metadata.scan_height < 0:
        valid = False
        messages.append("Scan width and height cannot be negative")

    message = (
        "; ".join(messages)
        if messages
        else "Header dimensions and scan sizes are valid"
    )

    return ValidationItem("header", valid, message)


def validate_header_warnings(metadata: HeaderMetadata) -> list[ValidationItem]:
    """Return warning-level checks on the scan geometry."""
    if metadata.size_x <= 0 or metadata.size_y <= 0:
        return []

    items: list[ValidationItem] = []

    zero_size = metadata.scan_width == 0 or metadata.scan_height == 0

    items.append(
        ValidationItem(
            "scan_size",
            not zero_size,
            "Scan width and height are not zero"
            if not zero_size
            else "ScanWidth or ScanHeight is zero, so the pixel size is zero",
            severity="warning",
        )
    )

    if not zero_size:
        pitch_x = metadata.scan_width / metadata.size_x
        pitch_y = metadata.scan_height / metadata.size_y

        square = max(pitch_x, pitch_y) / min(pitch_x, pitch_y) <= 1.01

        items.append(
            ValidationItem(
                "pixel_shape",
                square,
                "Pixels are square"
                if square
                else (
                    f"Pixels are not square: {pitch_x:g} x {pitch_y:g} "
                    f"{metadata.scan_unit}".strip()
                ),
                severity="warning",
            )
        )

    return items


def validate_x_axis(x_values, metadata: HeaderMetadata) -> list[ValidationItem]:
    """Validate X-axis length, finiteness, and monotonicity."""
    values = np.asarray(x_values)
    items = []

    length_valid = values.ndim == 1 and values.size == metadata.size_graph

    items.append(
        ValidationItem(
            "x_length",
            length_valid,
            f"X-axis file has {values.size} values, matching SizeGraph"
            if length_valid
            else (
                f"X-axis file has {values.size} values, but the header "
                f"(SizeGraph) expects {metadata.size_graph}"
            ),
        )
    )

    numeric_valid = (
        values.ndim == 1
        and np.issubdtype(values.dtype, np.number)
        and bool(np.all(np.isfinite(values)))
    )

    items.append(
        ValidationItem(
            "x_numeric",
            numeric_valid,
            "X-axis values are finite numeric values"
            if numeric_valid
            else "X-axis contains values that are not finite numbers",
        )
    )

    monotonic = False

    if values.ndim == 1 and values.size > 1 and numeric_valid:
        differences = np.diff(values)
        monotonic = bool(np.all(differences > 0) or np.all(differences < 0))

    items.append(
        ValidationItem(
            "x_monotonic",
            monotonic,
            "X-axis is monotonic"
            if monotonic
            else "X-axis must be strictly increasing or strictly decreasing",
        )
    )

    return items


def _y_length_message(values: np.ndarray, metadata: HeaderMetadata) -> str:
    """Explain a Y-data length mismatch in terms of pixels and points."""
    if values.size % metadata.size_graph == 0:
        spectra = values.size // metadata.size_graph

        return (
            f"Y file holds {spectra} spectra of {metadata.size_graph} points, "
            f"but the header expects {metadata.pixel_count} pixels "
            f"({metadata.size_x} x {metadata.size_y})"
        )

    return (
        f"Y file has {values.size} values, but the header expects "
        f"{metadata.expected_y_values} ({metadata.size_x} x "
        f"{metadata.size_y} x {metadata.size_graph})"
    )


def validate_y_data(y_values, metadata: HeaderMetadata) -> list[ValidationItem]:
    """Validate flat Y-data length and numeric finiteness."""
    values = np.asarray(y_values)

    length_valid = (
        values.ndim == 1 and values.size == metadata.expected_y_values
    )

    numeric_valid = (
        values.ndim == 1
        and np.issubdtype(values.dtype, np.number)
        and bool(np.all(np.isfinite(values)))
    )

    if numeric_valid:
        numeric_message = "Y-data values are finite numeric values"
    elif values.ndim == 1 and np.issubdtype(values.dtype, np.number):
        bad = int(np.count_nonzero(~np.isfinite(values)))
        numeric_message = f"Y-data contains {bad} values that are not finite"
    else:
        numeric_message = "Y-data contains values that are not numbers"

    return [
        ValidationItem(
            "y_length",
            length_valid,
            f"Y file has {values.size} values, matching the header"
            if length_valid
            else _y_length_message(values, metadata),
        ),
        ValidationItem("y_numeric", numeric_valid, numeric_message),
    ]


def validate_data_warnings(y_values) -> list[ValidationItem]:
    """Return warning-level checks on the intensity values."""
    values = np.asarray(y_values)

    if (
        values.size == 0
        or not np.issubdtype(values.dtype, np.number)
        or not np.all(np.isfinite(values))
    ):
        return []

    constant = bool(np.ptp(values) == 0)

    return [
        ValidationItem(
            "y_constant",
            not constant,
            "Y-data varies"
            if not constant
            else "Every Y value is identical; the file may be empty or wrong",
            severity="warning",
        )
    ]


def validate_dataset(
    metadata: HeaderMetadata,
    x_values,
    y_values,
) -> DatasetValidationReport:
    """Run all structural checks and return a report for the GUI."""
    items = [validate_header(metadata)]
    items.extend(validate_header_warnings(metadata))
    items.extend(validate_x_axis(x_values, metadata))
    items.extend(validate_y_data(y_values, metadata))
    items.extend(validate_data_warnings(y_values))

    errors = [
        item.message
        for item in items
        if not item.valid and item.severity == "error"
    ]

    warnings = [
        item.message
        for item in items
        if not item.valid and item.severity == "warning"
    ]

    def check(name: str) -> bool:
        return next(item.valid for item in items if item.name == name)

    x_length_valid = check("x_length")
    y_length_valid = check("y_length")
    x_monotonic = check("x_monotonic")
    header_valid = check("header")

    return DatasetValidationReport(
        is_valid=not errors and x_monotonic,
        header_readable=header_valid,
        x_length_valid=x_length_valid,
        y_length_valid=y_length_valid,
        dimensions_compatible=header_valid and x_length_valid and y_length_valid,
        x_monotonic=x_monotonic,
        errors=errors,
        warnings=warnings,
        items=items,
    )