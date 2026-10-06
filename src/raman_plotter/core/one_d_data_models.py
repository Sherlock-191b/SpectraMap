from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class OneDDataset:
    """Represent one generic imported X-Y dataset."""

    x_values: np.ndarray
    y_values: np.ndarray

    source_path: Path | str | None = None
    dataset_name: str = ""

    x_label: str = "X"
    y_label: str = "Y"

    x_unit: str = ""
    y_unit: str = ""

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Convert X/Y arrays to float arrays and validate basic shape."""
        self.x_values = np.asarray(
            self.x_values,
            dtype=float,
        ).reshape(-1)

        self.y_values = np.asarray(
            self.y_values,
            dtype=float,
        ).reshape(-1)

        if self.x_values.size != self.y_values.size:
            raise ValueError(
                "X and Y arrays must contain "
                "the same number of values"
            )

        if self.x_values.size == 0:
            raise ValueError(
                "X and Y arrays cannot be empty"
            )

        if not np.all(
            np.isfinite(
                self.x_values
            )
        ):
            raise ValueError(
                "X values must all be finite"
            )

        if not np.all(
            np.isfinite(
                self.y_values
            )
        ):
            raise ValueError(
                "Y values must all be finite"
            )

    @property
    def point_count(self) -> int:
        """Return the number of X-Y points."""
        return int(
            self.x_values.size
        )

    @property
    def x_range(self) -> tuple[float, float]:
        """Return minimum and maximum X values."""
        return (
            float(np.min(self.x_values)),
            float(np.max(self.x_values)),
        )

    @property
    def y_range(self) -> tuple[float, float]:
        """Return minimum and maximum Y values."""
        return (
            float(np.min(self.y_values)),
            float(np.max(self.y_values)),
        )


@dataclass
class ROISelection:
    """Represent an optional selected X-axis region of interest."""

    start: float | None = None
    end: float | None = None
    active: bool = False

    def normalized_bounds(
        self,
    ) -> tuple[float, float] | None:
        """Return active ROI bounds in increasing order."""
        if (
            not self.active
            or self.start is None
            or self.end is None
        ):
            return None

        return (
            min(
                float(self.start),
                float(self.end),
            ),
            max(
                float(self.start),
                float(self.end),
            ),
        )

    def contains(
        self,
        x_values,
    ) -> np.ndarray:
        """Return a Boolean mask for X values inside the active ROI."""
        values = np.asarray(
            x_values,
            dtype=float,
        )

        bounds = self.normalized_bounds()

        if bounds is None:
            return np.ones(
                values.shape,
                dtype=bool,
            )

        start, end = bounds

        return (
            (values >= start)
            & (values <= end)
        )

    def clear(self) -> None:
        """Disable ROI selection and remove ROI bounds."""
        self.start = None
        self.end = None
        self.active = False


@dataclass
class BaselineResult:
    """Store an estimated baseline and corrected signal."""

    method: str = "None"

    baseline_values: np.ndarray | None = None
    corrected_values: np.ndarray | None = None

    parameters: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Convert available baseline arrays to float NumPy arrays."""
        if self.baseline_values is not None:
            self.baseline_values = np.asarray(
                self.baseline_values,
                dtype=float,
            ).reshape(-1)

        if self.corrected_values is not None:
            self.corrected_values = np.asarray(
                self.corrected_values,
                dtype=float,
            ).reshape(-1)


@dataclass
class DetectedPeak:
    """Store one detected local peak."""

    index: int
    x_position: float
    y_position: float

    prominence: float | None = None
    estimated_fwhm: float | None = None


@dataclass
class OneDPeakResult:
    """Store fitted parameters for one individual fitted peak."""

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


@dataclass
class OneDPeakFitResult:
    """Store complete fit data for one 1D fitting operation."""

    model_name: str = ""

    peak_results: list[OneDPeakResult] = field(
        default_factory=list
    )

    total_fitted_curve: np.ndarray | None = None

    component_curves: list[np.ndarray] = field(
        default_factory=list
    )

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

    warnings: list[str] = field(
        default_factory=list
    )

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

    def __post_init__(self) -> None:
        """Convert available result arrays to float NumPy arrays."""
        if self.total_fitted_curve is not None:
            self.total_fitted_curve = np.asarray(
                self.total_fitted_curve,
                dtype=float,
            ).reshape(-1)

        self.component_curves = [
            np.asarray(
                curve,
                dtype=float,
            ).reshape(-1)
            for curve in self.component_curves
        ]

        if self.baseline_curve is not None:
            self.baseline_curve = np.asarray(
                self.baseline_curve,
                dtype=float,
            ).reshape(-1)

        if self.residual is not None:
            self.residual = np.asarray(
                self.residual,
                dtype=float,
            ).reshape(-1)


@dataclass
class OneDAnalysisState:
    """Store the complete non-destructive 1D analysis state."""

    dataset: OneDDataset | None = None

    roi: ROISelection = field(
        default_factory=ROISelection
    )

    baseline_result: BaselineResult | None = None

    detected_peaks: list[DetectedPeak] = field(
        default_factory=list
    )

    fit_result: OneDPeakFitResult | None = None

    processing_steps: list[dict[str, Any]] = field(
        default_factory=list
    )

    def add_processing_step(
        self,
        action: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Record one analysis action for reproducibility."""
        self.processing_steps.append(
            {
                "action": action,
                "details": dict(
                    details or {}
                ),
            }
        )

    def clear_derived_results(self) -> None:
        """Clear baseline, peaks, and fit while preserving raw data and ROI."""
        self.baseline_result = None
        self.detected_peaks = []
        self.fit_result = None