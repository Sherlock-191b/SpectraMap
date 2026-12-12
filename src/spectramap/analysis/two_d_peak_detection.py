# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from __future__ import annotations

import numpy as np

from ..core.two_d_data_models import (
    SpectralPeakCandidate,
)
from .peak_detection import (
    as_spectral_candidates,
    detect_spectrum_peaks,
)


def detect_roi_peaks(
    x_values,
    y_values,
    minimum_prominence: float = 0.0,
    minimum_distance_points: int = 1,
    minimum_width_points: float = 1.0,
    *,
    direction: str = "Positive only",
) -> list[SpectralPeakCandidate]:
    """Detect editable peak candidates inside the selected 2D ROI.

    minimum_prominence is in Y units, and the distance and width limits
    are in samples (all as before). The peaks are found by the shared
    detector in peak_detection.py.
    """
    x = np.asarray(x_values, dtype=float).reshape(-1)
    y = np.asarray(y_values, dtype=float).reshape(-1)

    if x.size != y.size:
        raise ValueError(
            "X and Y arrays must have equal length."
        )

    if x.size < 3:
        raise ValueError(
            "At least three ROI points are required."
        )

    if not np.all(np.isfinite(x)):
        raise ValueError(
            "Peak detection requires finite X values."
        )

    if not np.all(np.isfinite(y)):
        raise ValueError(
            "Peak detection requires finite Y values."
        )

    spacing = float(
        np.median(np.abs(np.diff(x)))
    )

    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError(
            "Could not determine spectral-axis spacing."
        )

    data_range = float(np.ptp(y))

    prominence_percent = 0.0

    if data_range > 0.0:
        prominence_percent = (
            max(0.0, float(minimum_prominence))
            / data_range
            * 100.0
        )

    distance_samples = max(
        1,
        int(minimum_distance_points),
    )

    width_samples = max(
        1.0,
        float(minimum_width_points),
    )

    candidates = detect_spectrum_peaks(
        x,
        y,
        direction=direction,
        minimum_prominence_percent=prominence_percent,
        minimum_separation=(distance_samples - 0.5) * spacing,
        minimum_width=width_samples * spacing,
    )

    return as_spectral_candidates(candidates)


def renumber_peak_candidates(
    candidates: list[SpectralPeakCandidate],
) -> list[SpectralPeakCandidate]:
    """Renumber approved/displayed candidates in X order."""
    ordered = sorted(
        candidates,
        key=lambda peak: peak.x_position,
    )

    for number, peak in enumerate(
        ordered,
        start=1,
    ):
        peak.peak_id = number

    return ordered