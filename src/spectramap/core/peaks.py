# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Peak candidates and peak-detection settings shared by 1D and 2D."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DetectedPeak:
    """One detected or manually selected peak on a spectrum."""

    index: int
    x_position: float
    y_position: float

    prominence: float | None = None
    estimated_fwhm: float | None = None

    # Used by the 2D workflow.
    peak_id: int | None = None
    approved: bool = True
    manually_added: bool = False


class SpectralPeakCandidate(DetectedPeak):
    """Legacy 2D constructor order: SpectralPeakCandidate(peak_id, index, ...)."""

    def __init__(
        self,
        peak_id: int,
        index: int,
        x_position: float,
        y_position: float,
        prominence: float | None = None,
        estimated_fwhm: float | None = None,
        approved: bool = True,
        manually_added: bool = False,
    ):
        super().__init__(
            index=index,
            x_position=x_position,
            y_position=y_position,
            prominence=prominence,
            estimated_fwhm=estimated_fwhm,
            peak_id=peak_id,
            approved=approved,
            manually_added=manually_added,
        )


@dataclass
class PeakDetectionSettings:
    """User-controlled peak-detection settings."""

    minimum_prominence: float = 0.0
    minimum_distance_points: int = 1
    minimum_width_points: float = 1.0