# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Data models for the 1D plotter."""


from __future__ import annotations


from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


import numpy as np


from .constants import DUPLICATE_X_AVERAGE, DUPLICATE_X_ERROR
from .errors import DataShapeError, DataValidationError, DuplicateXError
from .peaks import DetectedPeak
from .roi import ROI, ROISelection



def _axis_text(label: str, unit: str) -> str:
    """Return 'Label (unit)', or just the label when there is no unit."""
    return f"{label} ({unit})" if unit else label



@dataclass
class OneDDataset:
    """One generic imported X-Y dataset."""

    x_values: np.ndarray
    y_values: np.ndarray

    source_path: Path | str | None = None
    dataset_name: str = ""

    x_label: str = "X"
    y_label: str = "Y"

    x_unit: str = ""
    y_unit: str = ""

    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Convert X/Y arrays to float arrays and validate basic shape."""
        self.x_values = np.asarray(self.x_values, dtype=float).reshape(-1)
        self.y_values = np.asarray(self.y_values, dtype=float).reshape(-1)

        if self.x_values.size != self.y_values.size:
            raise DataShapeError(
                "X and Y arrays must contain the same number of values"
            )

        if self.x_values.size == 0:
            raise DataValidationError("X and Y arrays cannot be empty")

        if not np.all(np.isfinite(self.x_values)):
            raise DataValidationError("X values must all be finite")

        if not np.all(np.isfinite(self.y_values)):
            raise DataValidationError("Y values must all be finite")

    @classmethod
    def from_arrays(
        cls,
        x_values,
        y_values,
        duplicate_policy: str = DUPLICATE_X_ERROR,
        **fields: Any,
    ) -> "OneDDataset":
        """Build a dataset sorted by ascending x.

        y values follow their x values. Repeated x values raise
        DuplicateXError, or are averaged when duplicate_policy is "average".
        What was done is recorded in the dataset metadata.
        """
        x = np.asarray(x_values, dtype=float).reshape(-1)
        y = np.asarray(y_values, dtype=float).reshape(-1)

        if x.size != y.size:
            raise DataShapeError(
                f"X has {x.size} values but Y has {y.size}. "
                "Both must have the same length."
            )

        bad = int(np.count_nonzero(~np.isfinite(x) | ~np.isfinite(y)))

        if bad:
            raise DataValidationError(
                f"{bad} row(s) contain empty or non-numeric values."
            )

        order = np.argsort(x, kind="stable")
        was_sorted = bool(np.array_equal(order, np.arange(x.size)))

        x = x[order]
        y = y[order]

        unique_x, inverse, counts = np.unique(
            x, return_inverse=True, return_counts=True
        )

        duplicate_count = int(x.size - unique_x.size)

        if duplicate_count:
            if duplicate_policy != DUPLICATE_X_AVERAGE:
                raise DuplicateXError(duplicate_count)

            y = np.bincount(inverse.reshape(-1), weights=y) / counts
            x = unique_x

        metadata = dict(fields.pop("metadata", None) or {})
        metadata["sorted_on_import"] = not was_sorted
        metadata["repeated_x_values_averaged"] = duplicate_count

        return cls(x_values=x, y_values=y, metadata=metadata, **fields)

    @property
    def x_axis_text(self) -> str:
        """Return the x axis label with its unit."""
        return _axis_text(self.x_label, self.x_unit)

    @property
    def y_axis_text(self) -> str:
        """Return the y axis label with its unit."""
        return _axis_text(self.y_label, self.y_unit)

    @property
    def is_sorted(self) -> bool:
        """Return whether x is strictly increasing."""
        return bool(np.all(np.diff(self.x_values) > 0))

    @property
    def point_count(self) -> int:
        """Return the number of X-Y points."""
        return int(self.x_values.size)

    @property
    def x_range(self) -> tuple[float, float]:
        """Return minimum and maximum X values."""
        return (float(np.min(self.x_values)), float(np.max(self.x_values)))

    @property
    def y_range(self) -> tuple[float, float]:
        """Return minimum and maximum Y values."""
        return (float(np.min(self.y_values)), float(np.max(self.y_values)))



@dataclass
class BaselineResult:
    """An estimated baseline and the corrected signal."""

    method: str = "None"

    baseline_values: np.ndarray | None = None
    corrected_values: np.ndarray | None = None

    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Convert available baseline arrays to float NumPy arrays."""
        if self.baseline_values is not None:
            self.baseline_values = np.asarray(
                self.baseline_values, dtype=float
            ).reshape(-1)

        if self.corrected_values is not None:
            self.corrected_values = np.asarray(
                self.corrected_values, dtype=float
            ).reshape(-1)



@dataclass
class OneDPeakResult:
    """Fitted parameters for one individual fitted peak."""

    peak_number: int

    center: float | None = None
    height: float | None = None
    fwhm: float | None = None
    area: float | None = None

    center_error: float | None = None
    height_error: float | None = None
    fwhm_error: float | None = None
    area_error: float | None = None

    fixed_center: bool = False
    fixed_height: bool = False
    fixed_fwhm: bool = False

    # Pseudo-Voigt Lorentzian fraction (None for Gaussian/Lorentzian).
    mixing: float | None = None
    mixing_error: float | None = None
    fixed_mixing: bool = False

    # +1 for a peak, -1 for a dip.
    polarity: int = 1



@dataclass
class OneDPeakFitResult:
    """Complete fit data for one 1D fitting operation."""

    model_name: str = ""

    peak_results: list[OneDPeakResult] = field(default_factory=list)

    total_fitted_curve: np.ndarray | None = None

    component_curves: list[np.ndarray] = field(default_factory=list)

    baseline_curve: np.ndarray | None = None
    residual: np.ndarray | None = None

    r_squared: float | None = None
    rss: float | None = None
    rmse: float | None = None
    reduced_chi_squared: float | None = None
    aic: float | None = None
    bic: float | None = None

    parameter_count: int | None = None
    degrees_of_freedom: int | None = None

    fit_status: str = "not_fitted"

    warnings: list[str] = field(default_factory=list)

    normalized_rss: float | None = None
    valid_peak_count: int | None = None
    weak_peak_count: int = 0
    boundary_peak_count: int = 0
    narrow_peak_count: int = 0
    broad_peak_count: int = 0
    unresolved_overlap_count: int = 0

    model_score: float | None = None
    selection_status: str = "not_evaluated"
    bic_improvement: float | None = None
    residual_evidence: bool | None = None

    error_message: str | None = None

    # Extra statistics used by the automatic model survey.
    adjusted_r_squared: float | None = None
    aicc: float | None = None
    durbin_watson: float | None = None
    noise_estimate: float | None = None

    # Settings that produced this fit, written into exported metadata.
    input_kind: str = "raw"
    baseline_mode: str | None = None
    peak_direction: str = "Positive only"
    roi_bounds: tuple[float, float] | None = None
    fit_settings: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Convert available result arrays to float NumPy arrays."""
        if self.total_fitted_curve is not None:
            self.total_fitted_curve = np.asarray(
                self.total_fitted_curve, dtype=float
            ).reshape(-1)

        self.component_curves = [
            np.asarray(curve, dtype=float).reshape(-1)
            for curve in self.component_curves
        ]

        if self.baseline_curve is not None:
            self.baseline_curve = np.asarray(
                self.baseline_curve, dtype=float
            ).reshape(-1)

        if self.residual is not None:
            self.residual = np.asarray(
                self.residual, dtype=float
            ).reshape(-1)



@dataclass
class ModelCandidate:
    """One peak-count model tried by the automatic deconvolution."""

    peak_count: int
    fit_result: OneDPeakFitResult

    rank: int | None = None
    delta_bic: float | None = None

    passed_checks: bool = True
    rejection_reasons: list[str] = field(default_factory=list)



@dataclass
class ModelComparison:
    """Outcome of comparing 1 to N peak models on the same data."""

    candidates: list[ModelCandidate] = field(default_factory=list)

    best_index: int | None = None
    next_best_index: int | None = None

    criterion: str = "BIC"
    warnings: list[str] = field(default_factory=list)

    @property
    def best(self) -> ModelCandidate | None:
        """Return the selected model, if any."""
        if self.best_index is None:
            return None

        return self.candidates[self.best_index]

    @property
    def next_best(self) -> ModelCandidate | None:
        """Return the runner-up model, if any."""
        if self.next_best_index is None:
            return None

        return self.candidates[self.next_best_index]



@dataclass
class OneDAnalysisState:
    """The complete non-destructive 1D analysis state."""

    dataset: OneDDataset | None = None

    roi: ROI = field(default_factory=ROI)

    baseline_result: BaselineResult | None = None

    detected_peaks: list[DetectedPeak] = field(default_factory=list)

    fit_result: OneDPeakFitResult | None = None

    processing_steps: list[dict[str, Any]] = field(default_factory=list)

    comparison: ModelComparison | None = None

    def add_processing_step(
        self,
        action: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Record one analysis action for reproducibility."""
        self.processing_steps.append(
            {"action": action, "details": dict(details or {})}
        )

    def clear_derived_results(self) -> None:
        """Clear baseline, peaks, and fits while keeping raw data and ROI."""
        self.baseline_result = None
        self.detected_peaks = []
        self.fit_result = None
        self.comparison = None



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