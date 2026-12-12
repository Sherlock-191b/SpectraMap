# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from dataclasses import dataclass

import numpy as np

from ..core.one_d_data_models import (
    ROISelection,
)


@dataclass
class ROIValidationResult:
    """Store the result of validating one 1D region of interest."""

    valid: bool
    message: str
    point_count: int
    start: float | None = None
    end: float | None = None


def normalize_roi(
    start: float,
    end: float,
) -> tuple[float, float]:
    """Return ROI boundaries in increasing order."""
    start_value = float(
        start
    )

    end_value = float(
        end
    )

    return (
        min(
            start_value,
            end_value,
        ),
        max(
            start_value,
            end_value,
        ),
    )


def create_roi_mask(
    x_values,
    start: float,
    end: float,
) -> np.ndarray:
    """Return True for every X value inside inclusive ROI bounds."""
    values = np.asarray(
        x_values,
        dtype=float,
    ).reshape(-1)

    roi_start, roi_end = normalize_roi(
        start,
        end,
    )

    return (
        (values >= roi_start)
        & (values <= roi_end)
    )


def extract_roi(
    x_values,
    y_values,
    roi: ROISelection,
) -> tuple[np.ndarray, np.ndarray]:
    """Return X/Y points inside active ROI or all points when ROI is inactive."""
    x_array = np.asarray(
        x_values,
        dtype=float,
    ).reshape(-1)

    y_array = np.asarray(
        y_values,
        dtype=float,
    ).reshape(-1)

    if x_array.size != y_array.size:
        raise ValueError(
            "X and Y arrays must have the same length"
        )

    mask = roi.contains(
        x_array
    )

    return (
        x_array[mask],
        y_array[mask],
    )


def validate_roi(
    roi: ROISelection,
    x_values,
    minimum_points: int = 3,
) -> ROIValidationResult:
    """Check whether an active ROI contains enough usable X values."""
    x_array = np.asarray(
        x_values,
        dtype=float,
    ).reshape(-1)

    if x_array.size == 0:
        return ROIValidationResult(
            valid=False,
            message=(
                "Cannot validate ROI because "
                "the dataset is empty"
            ),
            point_count=0,
        )

    bounds = roi.normalized_bounds()

    if bounds is None:
        return ROIValidationResult(
            valid=True,
            message=(
                "ROI is inactive; the full dataset "
                "will be used"
            ),
            point_count=int(
                x_array.size
            ),
        )

    start, end = bounds

    mask = create_roi_mask(
        x_array,
        start,
        end,
    )

    point_count = int(
        np.count_nonzero(mask)
    )

    valid = point_count >= int(
        minimum_points
    )

    message = (
        f"ROI contains {point_count} data points"
        if valid
        else (
            f"ROI contains only {point_count} data "
            f"points; at least {minimum_points} "
            "are required"
        )
    )

    return ROIValidationResult(
        valid=valid,
        message=message,
        point_count=point_count,
        start=start,
        end=end,
    )


def full_dataset_roi(
    x_values,
) -> ROISelection:
    """Create an active ROI spanning the entire X-axis range."""
    values = np.asarray(
        x_values,
        dtype=float,
    ).reshape(-1)

    if values.size == 0:
        raise ValueError(
            "Cannot create a full-dataset ROI "
            "for an empty X array"
        )

    return ROISelection(
        start=float(
            np.min(values)
        ),
        end=float(
            np.max(values)
        ),
        active=True,
    )