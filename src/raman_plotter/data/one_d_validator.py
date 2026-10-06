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

    errors: list[str] = field(
        default_factory=list
    )

    warnings: list[str] = field(
        default_factory=list
    )

    items: list[OneDValidationItem] = field(
        default_factory=list
    )


def validate_minimum_point_count(
    x_values,
    minimum_points: int = 2,
) -> OneDValidationItem:
    """Check whether the dataset has enough points to plot."""
    values = np.asarray(
        x_values,
    ).reshape(-1)

    valid = values.size >= int(
        minimum_points
    )

    return OneDValidationItem(
        name="minimum_point_count",
        valid=valid,
        message=(
            f"Dataset contains {values.size} points; "
            f"minimum required is {minimum_points}"
        ),
    )


def validate_x_monotonic(
    x_values,
) -> OneDValidationItem:
    """Check whether X values are strictly increasing or decreasing."""
    values = np.asarray(
        x_values,
        dtype=float,
    ).reshape(-1)

    if values.size < 2:
        return OneDValidationItem(
            name="x_monotonic",
            valid=False,
            message=(
                "X-axis requires at least two values "
                "to check monotonicity"
            ),
        )

    if not np.all(
        np.isfinite(values)
    ):
        return OneDValidationItem(
            name="x_monotonic",
            valid=False,
            message=(
                "X-axis contains non-finite values"
            ),
        )

    differences = np.diff(
        values
    )

    increasing = bool(
        np.all(differences > 0)
    )

    decreasing = bool(
        np.all(differences < 0)
    )

    valid = increasing or decreasing

    if increasing:
        message = (
            "X-axis is strictly increasing"
        )

    elif decreasing:
        message = (
            "X-axis is strictly decreasing"
        )

    else:
        message = (
            "X-axis must be strictly increasing "
            "or strictly decreasing with no duplicates"
        )

    return OneDValidationItem(
        name="x_monotonic",
        valid=valid,
        message=message,
    )


def validate_dataset_name(
    name: str,
) -> OneDValidationItem:
    """Check whether an optional dataset display name is usable."""
    valid = bool(
        str(name).strip()
    )

    return OneDValidationItem(
        name="dataset_name",
        valid=valid,
        message=(
            "Dataset name is valid"
            if valid
            else "Dataset name is empty"
        ),
        severity="warning",
    )


def validate_xy_arrays(
    x_values,
    y_values,
) -> list[OneDValidationItem]:
    """Validate X/Y lengths, shapes, numeric values, and finiteness."""
    x_array = np.asarray(
        x_values,
    )

    y_array = np.asarray(
        y_values,
    )

    x_is_one_dimensional = (
        x_array.ndim == 1
    )

    y_is_one_dimensional = (
        y_array.ndim == 1
    )

    x_length_valid = (
        x_is_one_dimensional
        and x_array.size > 0
    )

    y_length_valid = (
        y_is_one_dimensional
        and y_array.size > 0
    )

    equal_length = (
        x_array.size == y_array.size
    )

    try:
        x_float = np.asarray(
            x_values,
            dtype=float,
        ).reshape(-1)

        y_float = np.asarray(
            y_values,
            dtype=float,
        ).reshape(-1)

        finite_values_valid = bool(
            np.all(np.isfinite(x_float))
            and np.all(np.isfinite(y_float))
        )

    except (
        TypeError,
        ValueError,
    ):
        finite_values_valid = False

    return [
        OneDValidationItem(
            name="x_length",
            valid=x_length_valid,
            message=(
                f"X-axis contains {x_array.size} "
                "one-dimensional values"
                if x_length_valid
                else (
                    "X-axis must contain one or more "
                    "one-dimensional values"
                )
            ),
        ),

        OneDValidationItem(
            name="y_length",
            valid=y_length_valid,
            message=(
                f"Y-axis contains {y_array.size} "
                "one-dimensional values"
                if y_length_valid
                else (
                    "Y-axis must contain one or more "
                    "one-dimensional values"
                )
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
                else (
                    "X and Y values must be finite "
                    "numeric values"
                )
            ),
        ),
    ]


def build_one_d_validation_report(
    items: list[OneDValidationItem],
) -> OneDValidationReport:
    """Build one combined validation report from validation items."""
    item_lookup = {
        item.name: item
        for item in items
    }

    errors = [
        item.message
        for item in items
        if (
            not item.valid
            and item.severity == "error"
        )
    ]

    warnings = [
        item.message
        for item in items
        if (
            not item.valid
            and item.severity == "warning"
        )
    ]

    return OneDValidationReport(
        is_valid=not errors,

        x_length_valid=item_lookup.get(
            "x_length",
            OneDValidationItem(
                "x_length",
                False,
                "",
            ),
        ).valid,

        y_length_valid=item_lookup.get(
            "y_length",
            OneDValidationItem(
                "y_length",
                False,
                "",
            ),
        ).valid,

        finite_values_valid=item_lookup.get(
            "finite_values",
            OneDValidationItem(
                "finite_values",
                False,
                "",
            ),
        ).valid,

        x_monotonic=item_lookup.get(
            "x_monotonic",
            OneDValidationItem(
                "x_monotonic",
                False,
                "",
            ),
        ).valid,

        minimum_point_count_valid=item_lookup.get(
            "minimum_point_count",
            OneDValidationItem(
                "minimum_point_count",
                False,
                "",
            ),
        ).valid,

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
    items = validate_xy_arrays(
        x_values,
        y_values,
    )

    try:
        x_float = np.asarray(
            x_values,
            dtype=float,
        ).reshape(-1)

    except (
        TypeError,
        ValueError,
    ):
        x_float = np.asarray(
            [],
            dtype=float,
        )

    items.append(
        validate_minimum_point_count(
            x_float,
            minimum_points,
        )
    )

    items.append(
        validate_x_monotonic(
            x_float,
        )
    )

    items.append(
        validate_dataset_name(
            dataset_name,
        )
    )

    return build_one_d_validation_report(
        items
    )