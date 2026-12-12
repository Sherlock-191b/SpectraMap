# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from dataclasses import dataclass, field

import numpy as np


@dataclass
class OneDValidationItem:
    """Store one 1D data-validation result."""

    name: str
    valid: bool
    message: str
    severity: str = "error"


@dataclass
class OneDValidationReport:
    """Combine all validation checks for one X-Y dataset."""

    is_valid: bool

    x_length_valid: bool
    y_length_valid: bool

    finite_values_valid: bool
    x_monotonic: bool

    minimum_point_count_valid: bool

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    items: list[OneDValidationItem] = field(default_factory=list)


# Below this many points a peak fit is rarely meaningful.
FITTING_POINT_WARNING_LIMIT = 10


def validate_minimum_point_count(
    x_values,
    minimum_points: int = 2,
) -> OneDValidationItem:
    """Check whether the dataset has enough points to plot."""
    values = np.asarray(x_values).reshape(-1)

    return OneDValidationItem(
        name="minimum_point_count",
        valid=values.size >= int(minimum_points),
        message=(
            f"Dataset contains {values.size} points; "
            f"minimum required is {minimum_points}"
        ),
    )


def validate_few_points(x_values) -> OneDValidationItem:
    """Warn when there are too few points for reliable fitting."""
    count = np.asarray(x_values).reshape(-1).size

    return OneDValidationItem(
        name="few_points",
        valid=count >= FITTING_POINT_WARNING_LIMIT,
        message=(
            f"Dataset has only {count} points; "
            "peak fitting needs more to be reliable"
        ),
        severity="warning",
    )


def validate_x_monotonic(x_values) -> OneDValidationItem:
    """Report whether X is strictly increasing or decreasing.

    Unsorted X is not an error: data is sorted by ascending X on import.
    This item is therefore only a warning.
    """
    values = np.asarray(x_values, dtype=float).reshape(-1)

    if values.size < 2 or not np.all(np.isfinite(values)):
        return OneDValidationItem(
            name="x_monotonic",
            valid=False,
            message="X order could not be checked",
            severity="warning",
        )

    differences = np.diff(values)

    increasing = bool(np.all(differences > 0))
    decreasing = bool(np.all(differences < 0))

    if increasing:
        message = "X values are in ascending order"
    elif decreasing:
        message = (
            "X values are in descending order; "
            "they will be sorted ascending"
        )
    else:
        message = (
            "X values are not in order; "
            "they will be sorted ascending"
        )

    return OneDValidationItem(
        name="x_monotonic",
        valid=increasing or decreasing,
        message=message,
        severity="warning",
    )


def validate_x_repeated(x_values) -> OneDValidationItem:
    """Warn about repeated X values.

    Repeated X is resolved when the dataset is built: the user chooses to
    cancel or to average Y at each repeated X.
    """
    values = np.asarray(x_values, dtype=float).reshape(-1)

    repeated = int(values.size - np.unique(values).size)

    return OneDValidationItem(
        name="x_repeated",
        valid=repeated == 0,
        message=(
            "X values are all different"
            if repeated == 0
            else f"X contains {repeated} repeated value(s)"
        ),
        severity="warning",
    )


def validate_constant_y(y_values) -> OneDValidationItem:
    """Warn when every Y value is identical."""
    values = np.asarray(y_values, dtype=float).reshape(-1)

    constant = bool(values.size > 0 and np.ptp(values) == 0)

    return OneDValidationItem(
        name="y_constant",
        valid=not constant,
        message=(
            "Y values vary"
            if not constant
            else "Every Y value is identical; there is nothing to fit"
        ),
        severity="warning",
    )


def validate_dataset_name(name: str) -> OneDValidationItem:
    """Check whether an optional dataset display name is usable."""
    valid = bool(str(name).strip())

    return OneDValidationItem(
        name="dataset_name",
        valid=valid,
        message="Dataset name is valid" if valid else "Dataset name is empty",
        severity="warning",
    )


def validate_xy_arrays(x_values, y_values) -> list[OneDValidationItem]:
    """Validate X/Y lengths, shapes, numeric values, and finiteness."""
    x_array = np.asarray(x_values)
    y_array = np.asarray(y_values)

    x_length_valid = x_array.ndim == 1 and x_array.size > 0
    y_length_valid = y_array.ndim == 1 and y_array.size > 0
    equal_length = x_array.size == y_array.size

    try:
        x_float = np.asarray(x_values, dtype=float).reshape(-1)
        y_float = np.asarray(y_values, dtype=float).reshape(-1)

        finite_values_valid = bool(
            np.all(np.isfinite(x_float)) and np.all(np.isfinite(y_float))
        )
    except (TypeError, ValueError):
        finite_values_valid = False

    return [
        OneDValidationItem(
            name="x_length",
            valid=x_length_valid,
            message=(
                f"X-axis contains {x_array.size} one-dimensional values"
                if x_length_valid
                else "X-axis must contain one or more one-dimensional values"
            ),
        ),
        OneDValidationItem(
            name="y_length",
            valid=y_length_valid,
            message=(
                f"Y-axis contains {y_array.size} one-dimensional values"
                if y_length_valid
                else "Y-axis must contain one or more one-dimensional values"
            ),
        ),
        OneDValidationItem(
            name="equal_length",
            valid=equal_length,
            message=(
                "X and Y arrays have equal length"
                if equal_length
                else (
                    f"X has {x_array.size} values but "
                    f"Y has {y_array.size} values"
                )
            ),
        ),
        OneDValidationItem(
            name="finite_values",
            valid=finite_values_valid,
            message=(
                "X and Y values are finite numeric values"
                if finite_values_valid
                else "X and Y values must be finite numeric values"
            ),
        ),
    ]


def build_one_d_validation_report(
    items: list[OneDValidationItem],
) -> OneDValidationReport:
    """Build one combined validation report from validation items."""
    item_lookup = {item.name: item for item in items}

    def valid(name: str) -> bool:
        item = item_lookup.get(name)
        return bool(item.valid) if item is not None else False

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

    return OneDValidationReport(
        is_valid=not errors,
        x_length_valid=valid("x_length"),
        y_length_valid=valid("y_length"),
        finite_values_valid=valid("finite_values"),
        x_monotonic=valid("x_monotonic"),
        minimum_point_count_valid=valid("minimum_point_count"),
        errors=errors,
        warnings=warnings,
        items=items,
    )


def validate_one_d_dataset(
    x_values,
    y_values,
    dataset_name: str = "",
    minimum_points: int = 2,
) -> OneDValidationReport:
    """Run every standard validation check for an X-Y dataset."""
    items = validate_xy_arrays(x_values, y_values)

    try:
        x_float = np.asarray(x_values, dtype=float).reshape(-1)
        y_float = np.asarray(y_values, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        x_float = np.asarray([], dtype=float)
        y_float = np.asarray([], dtype=float)

    items.append(validate_minimum_point_count(x_float, minimum_points))

    if x_float.size and np.all(np.isfinite(x_float)):
        items.append(validate_x_monotonic(x_float))
        items.append(validate_x_repeated(x_float))

    if y_float.size and np.all(np.isfinite(y_float)):
        items.append(validate_constant_y(y_float))

    items.append(validate_few_points(x_float))
    items.append(validate_dataset_name(dataset_name))

    return build_one_d_validation_report(items)