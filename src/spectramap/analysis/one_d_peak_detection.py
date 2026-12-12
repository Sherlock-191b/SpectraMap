# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import numpy as np

from ..core.one_d_data_models import (
    DetectedPeak,
)
from .peak_detection import (
    as_detected_peaks,
    detect_spectrum_peaks,
)


def detect_peaks(
    x_values,
    y_values,
    minimum_height: float | None = None,
    minimum_distance: int | None = None,
    ignore_sharp_noise: bool = False,
    *,
    direction: str = "Positive only",
    minimum_prominence_percent: float = 0.0,
    minimum_separation: float | None = None,
    minimum_width: float = 0.0,
) -> list[DetectedPeak]:
    """Detect local peak locations in generic 1D X-Y data.

    minimum_height is an absolute Y level and minimum_distance is a number
    of samples (both as before). The keyword-only options use the shared
    detector: prominence as a percentage of the data range, and separation
    and width in X units.
    """
    x = np.asarray(
        x_values,
        dtype=float,
    ).reshape(-1)

    y = np.asarray(
        y_values,
        dtype=float,
    ).reshape(-1)

    if x.size != y.size:
        raise ValueError(
            "X and Y arrays must have equal length."
        )

    if x.size < 3:
        raise ValueError(
            "At least three data points are required "
            "for peak detection."
        )

    if not np.all(np.isfinite(x)):
        raise ValueError(
            "Peak detection requires finite X values."
        )

    if not np.all(np.isfinite(y)):
        raise ValueError(
            "Peak detection requires finite Y values."
        )

    data_range = float(np.ptp(y))

    height_percent = 0.0

    if minimum_height is not None and data_range > 0.0:
        height_value = float(minimum_height)

        if np.isfinite(height_value):
            height_percent = max(
                0.0,
                (height_value - float(np.min(y)))
                / data_range
                * 100.0,
            )

    separation = 0.0

    if minimum_separation is not None:
        separation = max(
            0.0,
            float(minimum_separation),
        )

    if minimum_distance is not None:
        spacing = float(
            np.median(
                np.abs(
                    np.diff(x)
                )
            )
        )

        distance_samples = max(
            1,
            int(minimum_distance),
        )

        separation = max(
            separation,
            (distance_samples - 0.5) * spacing,
        )

    candidates = detect_spectrum_peaks(
        x,
        y,
        direction=direction,
        minimum_prominence_percent=minimum_prominence_percent,
        minimum_height_percent=height_percent,
        minimum_separation=separation,
        minimum_width=minimum_width,
        ignore_sharp_noise=ignore_sharp_noise,
    )

    return as_detected_peaks(candidates)