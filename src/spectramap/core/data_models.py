# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Compatibility shim. New code should import from two_d_models.

The CalibratedSpectralDataset defined here is the older variant. It stays
until every module has been checked and moved to the single class in
two_d_models.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .two_d_models import (
    ApplicationDataset,
    FitResultMap,
    HeaderMetadata,
    PixelSelection,
    SingleFitResult,
    SpectralDataset,
)


@dataclass
class CalibratedSpectralDataset:
    """Older variant: per-pixel calibrated axes with physical coordinates."""

    metadata: HeaderMetadata

    spectral_axis: np.ndarray

    spectra: np.ndarray

    calibrated_axes: np.ndarray

    x_coordinates: np.ndarray
    y_coordinates: np.ndarray

    source_files: Mapping[str, Path | str] = field(default_factory=dict)

    @property
    def spectral_point_count(self) -> int:
        """Return the number of spectral points in each spectrum."""
        return int(self.spectra.shape[-1])


__all__ = [
    "ApplicationDataset",
    "CalibratedSpectralDataset",
    "FitResultMap",
    "HeaderMetadata",
    "PixelSelection",
    "SingleFitResult",
    "SpectralDataset",
]