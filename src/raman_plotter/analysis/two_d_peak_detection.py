from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, peak_widths

from ..core.two_d_data_models import (
    SpectralPeakCandidate,
)


def detect_roi_peaks(
    x_values,
    y_values,
    minimum_prominence: float = 0.0,
    minimum_distance_points: int = 1,
    minimum_width_points: float = 1.0,
) -> list[SpectralPeakCandidate]:
    """Detect editable peak candidates inside the selected 2D ROI."""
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

    differences = np.diff(x)

    if np.all(differences < 0):
        x = x[::-1]
        y = y[::-1]

    if not np.all(np.diff(x) > 0):
        raise ValueError(
            "X values must be strictly monotonic."
        )

    prominence = max(
        0.0,
        float(minimum_prominence),
    )

    distance = max(
        1,
        int(minimum_distance_points),
    )

    width = max(
        1.0,
        float(minimum_width_points),
    )

    indices, properties = find_peaks(
        y,
        prominence=prominence,
        distance=distance,
        width=width,
    )

    if indices.size == 0:
        return []

    widths = peak_widths(
        y,
        indices,
        rel_height=0.5,
    )[0]

    spacing = float(
        np.median(
            np.abs(
                np.diff(x)
            )
        )
    )

    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError(
            "Could not determine spectral-axis spacing."
        )

    prominences = properties.get(
        "prominences",
        np.zeros(indices.size),
    )

    candidates = []

    for number, index in enumerate(indices):
        estimated_fwhm = float(
            widths[number] * spacing
        )

        candidates.append(
            SpectralPeakCandidate(
                peak_id=number + 1,
                index=int(index),
                x_position=float(x[index]),
                y_position=float(y[index]),
                prominence=float(
                    prominences[number]
                ),
                estimated_fwhm=estimated_fwhm,
                approved=True,
                manually_added=False,
            )
        )

    return candidates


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