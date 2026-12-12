# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Region of interest (ROI) shared by the 1D and 2D plotters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import DataValidationError


@dataclass
class ROI:
    """An optional selected region on the x (spectral) axis."""

    start: float | None = None
    end: float | None = None
    active: bool = False

    def normalized_bounds(self) -> tuple[float, float] | None:
        """Return the active ROI limits in increasing order, or None."""
        if not self.active or self.start is None or self.end is None:
            return None

        return (
            min(float(self.start), float(self.end)),
            max(float(self.start), float(self.end)),
        )

    def mask(self, x_values) -> np.ndarray:
        """Return a Boolean mask of the x values inside the active ROI."""
        values = np.asarray(x_values, dtype=float)
        bounds = self.normalized_bounds()

        if bounds is None:
            return np.ones(values.shape, dtype=bool)

        start, end = bounds

        return (values >= start) & (values <= end)

    def contains(self, x_values) -> np.ndarray:
        """Alias of mask(), kept for the 1D code."""
        return self.mask(x_values)

    def point_count(self, x_values) -> int:
        """Return how many x values fall inside the ROI."""
        return int(np.count_nonzero(self.mask(x_values)))

    def has_enough_points(self, x_values, minimum_points: int) -> bool:
        """Return whether the ROI holds at least minimum_points values."""
        return self.point_count(x_values) >= int(minimum_points)

    def set_bounds(self, first: float, second: float, limits=None) -> None:
        """Set and activate the ROI.

        The two values may be given in any order. When limits=(low, high)
        is supplied, the bounds are clamped to it. Raises
        DataValidationError if no range is left.
        """
        start = min(float(first), float(second))
        end = max(float(first), float(second))

        if limits is not None:
            low, high = float(limits[0]), float(limits[1])
            start = min(max(start, low), high)
            end = min(max(end, low), high)

        if not end > start:
            raise DataValidationError(
                "The region of interest must cover a range of x values."
            )

        self.start = start
        self.end = end
        self.active = True

    def clear(self) -> None:
        """Disable the ROI and remove its bounds."""
        self.start = None
        self.end = None
        self.active = False


# Names used by older modules.
ROISelection = ROI
SpectralROI = ROI