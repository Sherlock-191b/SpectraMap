# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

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