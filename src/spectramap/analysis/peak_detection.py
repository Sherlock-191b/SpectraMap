# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Shared peak detection for 1D and 2D spectra.

All thresholds are expressed in the data's own units or as a percentage of
the data range, so they behave the same for counts, currents or any other
quantity and for any number of points.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks, peak_widths


@dataclass
class PeakCandidate:
    """One detected peak or dip."""

    index: int
    x_position: float
    y_position: float
    prominence: float
    estimated_fwhm: float | None
    polarity: int = 1


def _prepare_arrays(x_values, y_values):
    """Return finite X/Y sorted by increasing X plus the sorting order."""
    x = np.asarray(x_values, dtype=float).reshape(-1)
    y = np.asarray(y_values, dtype=float).reshape(-1)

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

    order = np.argsort(x, kind="stable")
    x_sorted = x[order]
    y_sorted = y[order]

    if np.any(np.diff(x_sorted) <= 0.0):
        raise ValueError(
            "X values must be strictly monotonic."
        )

    return x_sorted, y_sorted, order


def _signed_candidates(
    x,
    y,
    sign,
    prominence_level,
    height_level,
    require_wide,
):
    """Find peaks of sign * y and return raw candidate tuples."""
    signal = sign * y

    kwargs = {}

    if prominence_level is not None and prominence_level > 0.0:
        kwargs["prominence"] = prominence_level

    if height_level is not None:
        kwargs["height"] = float(np.min(signal)) + height_level

    if require_wide:
        kwargs["width"] = 2.0

    indices, properties = find_peaks(signal, **kwargs)

    if indices.size == 0:
        return []

    prominences = properties.get("prominences")

    if prominences is None:
        prominences = np.asarray(
            [
                peak_prominence_value(signal, int(index))
                for index in indices
            ]
        )

    widths, _, left_ips, right_ips = peak_widths(
        signal,
        indices,
        rel_height=0.5,
    )

    sample_positions = np.arange(x.size, dtype=float)
    left_x = np.interp(left_ips, sample_positions, x)
    right_x = np.interp(right_ips, sample_positions, x)

    return [
        (
            int(index),
            float(prominences[position]),
            float(right_x[position] - left_x[position]),
            int(sign),
        )
        for position, index in enumerate(indices)
    ]


def peak_prominence_value(signal, index: int) -> float:
    """Return the prominence of one local maximum."""
    from scipy.signal import peak_prominences

    return float(
        peak_prominences(signal, [index])[0][0]
    )


def detect_spectrum_peaks(
    x_values,
    y_values,
    direction: str = "Positive only",
    minimum_prominence_percent: float = 2.0,
    minimum_height_percent: float = 0.0,
    minimum_separation: float = 0.0,
    minimum_width: float = 0.0,
    ignore_sharp_noise: bool = False,
) -> list[PeakCandidate]:
    """Detect peaks and/or dips in one spectrum.

    minimum_prominence_percent and minimum_height_percent are percentages
    of the data range (maximum minus minimum). The height is measured
    above the lowest point (or below the highest point for dips).
    minimum_separation and minimum_width are in X units. The returned
    index refers to the original, unsorted input arrays.
    """
    from .fitting_models import direction_signs

    x, y, order = _prepare_arrays(x_values, y_values)

    data_range = float(np.ptp(y))

    if data_range <= 0.0:
        return []

    prominence_level = max(
        0.0,
        float(minimum_prominence_percent),
    ) / 100.0 * data_range

    height_percent = max(0.0, float(minimum_height_percent))
    height_level = (
        height_percent / 100.0 * data_range
        if height_percent > 0.0
        else None
    )

    raw = []

    for sign in direction_signs(direction):
        raw.extend(
            _signed_candidates(
                x,
                y,
                sign,
                prominence_level,
                height_level,
                bool(ignore_sharp_noise),
            )
        )

    signs = direction_signs(direction)

    if len(signs) == 2:
        # With both directions allowed, a peak must rise above and a dip
        # must fall below the median level, so the flat region between two
        # peaks is not reported as a dip.
        median_level = float(np.median(y))
        minimum_offset = max(prominence_level, np.finfo(float).tiny)
        raw = [
            item
            for item in raw
            if item[3] * (y[item[0]] - median_level) >= minimum_offset
        ]

    width_limit = max(0.0, float(minimum_width))
    raw = [item for item in raw if item[2] >= width_limit]

    separation = max(0.0, float(minimum_separation))
    raw.sort(key=lambda item: item[1], reverse=True)

    kept = []

    for item in raw:
        position = x[item[0]]

        if all(
            abs(position - x[other[0]]) >= separation
            for other in kept
        ):
            kept.append(item)

    kept.sort(key=lambda item: x[item[0]])

    return [
        PeakCandidate(
            index=int(order[index]),
            x_position=float(x[index]),
            y_position=float(y[index]),
            prominence=float(prominence),
            estimated_fwhm=float(fwhm),
            polarity=int(sign),
        )
        for index, prominence, fwhm, sign in kept
    ]


def as_detected_peaks(candidates: list[PeakCandidate]):
    """Convert candidates to the 1D DetectedPeak model."""
    from ..core.one_d_data_models import DetectedPeak

    return [
        DetectedPeak(
            index=peak.index,
            x_position=peak.x_position,
            y_position=peak.y_position,
            prominence=peak.prominence,
            estimated_fwhm=peak.estimated_fwhm,
        )
        for peak in candidates
    ]


def as_spectral_candidates(candidates: list[PeakCandidate]):
    """Convert candidates to the 2D SpectralPeakCandidate model."""
    from ..core.two_d_data_models import SpectralPeakCandidate

    return [
        SpectralPeakCandidate(
            peak_id=number,
            index=peak.index,
            x_position=peak.x_position,
            y_position=peak.y_position,
            prominence=peak.prominence,
            estimated_fwhm=peak.estimated_fwhm,
            approved=True,
            manually_added=False,
        )
        for number, peak in enumerate(candidates, start=1)
    ]