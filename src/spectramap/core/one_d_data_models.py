"""Compatibility shim. New code should import from one_d_models."""

from .one_d_models import (
    BaselineResult,
    DetectedPeak,
    ModelCandidate,
    ModelComparison,
    OneDAnalysisState,
    OneDDataset,
    OneDPeakFitResult,
    OneDPeakResult,
    ROISelection,
)

__all__ = [
    "BaselineResult",
    "DetectedPeak",
    "ModelCandidate",
    "ModelComparison",
    "OneDAnalysisState",
    "OneDDataset",
    "OneDPeakFitResult",
    "OneDPeakResult",
    "ROISelection",
]