"""Compatibility shim. New code should import from the new modules."""

from .peaks import PeakDetectionSettings, SpectralPeakCandidate
from .roi import SpectralROI
from .two_d_models import (
    CalibratedSpectralDataset,
    CalibrationMap,
    TwoDCalibrationSettings,
)

__all__ = [
    "CalibratedSpectralDataset",
    "CalibrationMap",
    "PeakDetectionSettings",
    "SpectralPeakCandidate",
    "SpectralROI",
    "TwoDCalibrationSettings",
]