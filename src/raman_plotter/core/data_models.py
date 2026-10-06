from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
import numpy as np

@dataclass(frozen=True)
class HeaderMetadata:
    """Parsed scan metadata from the instrument header."""
    size_x: int
    size_y: int
    size_graph: int
    scan_unit: str
    scan_width: float
    scan_height: float
    scan_origin_x: float
    scan_origin_y: float
    scan_origin_z: float
    x_axis_unit: str
    data_unit: str

    def __post_init__(self) -> None:
        """Validate dimensions and physical scan geometry."""
        for name, value in (
            ("size_x", self.size_x),
            ("size_y", self.size_y),
            ("size_graph", self.size_graph),
        ):
            if int(value) < 1:
                raise ValueError(
                    f"{name} must be at least 1."
                )

        for name, value in (
            ("scan_width", self.scan_width),
            ("scan_height", self.scan_height),
            ("scan_origin_x", self.scan_origin_x),
            ("scan_origin_y", self.scan_origin_y),
            ("scan_origin_z", self.scan_origin_z),
        ):
            if not np.isfinite(
                float(value)
            ):
                raise ValueError(
                    f"{name} must be finite."
                )

        if float(self.scan_width) < 0.0:
            raise ValueError(
                "scan_width cannot be negative."
            )

        if float(self.scan_height) < 0.0:
            raise ValueError(
                "scan_height cannot be negative."
            )

    @property
    def pixel_count(self) -> int:
        return self.size_x * self.size_y

    @property
    def expected_y_values(self) -> int:
        return self.pixel_count * self.size_graph

    @property
    def pixel_size_x(self) -> float:
        return self.scan_width / (self.size_x - 1) if self.size_x > 1 else 0.0

    @property
    def pixel_size_y(self) -> float:
        return self.scan_height / (self.size_y - 1) if self.size_y > 1 else 0.0

    @property
    def scan_extent(self) -> tuple[float, float, float, float]:
        return (0.0, self.scan_width, 0.0, self.scan_height)

@dataclass
class SpectralDataset:
    """Validated spectral data and its spatial coordinate grids."""
    metadata: HeaderMetadata
    spectral_axis: np.ndarray
    spectra: np.ndarray
    x_coordinates: np.ndarray
    y_coordinates: np.ndarray
    source_files: Mapping[str, Path | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.spectral_axis = np.asarray(self.spectral_axis, dtype=float)
        self.spectra = np.asarray(self.spectra, dtype=float)
        self.x_coordinates = np.asarray(self.x_coordinates, dtype=float)
        self.y_coordinates = np.asarray(self.y_coordinates, dtype=float)

    @property
    def spectral_point_count(self) -> int:
        return self.spectral_axis.size

    @property
    def spatial_shape(self) -> tuple[int, int]:
        return self.spectra.shape[:2]

    @property
    def scan_extent(self) -> tuple[float, float, float, float]:
        return self.metadata.scan_extent

@dataclass
class SingleFitResult:
    """Fit output for one spatial pixel."""
    peak_position: float | None = None
    peak_amplitude: float | None = None
    peak_intensity: float | None = None
    fwhm: float | None = None
    peak_area: float | None = None
    fit_residual: float | None = None
    r_squared: float | None = None

    baseline_type: str | None = None
    baseline: float | None = None
    baseline_slope: float | None = None
    baseline_curvature: float | None = None

    detected_peak_position: float | None = None
    initial_fwhm: float | None = None

    fit_minimum: float | None = None
    fit_maximum: float | None = None

    fitted_curve: np.ndarray | None = None
    fit_status: str = "fit_failed"
    error_message: str | None = None

@dataclass
class FitResultMap:
    """2D arrays of fitted properties for the complete scan."""
    peak_position: np.ndarray
    peak_amplitude: np.ndarray
    peak_intensity: np.ndarray
    fwhm: np.ndarray
    peak_area: np.ndarray
    fit_residual: np.ndarray
    r_squared: np.ndarray

    baseline: np.ndarray
    baseline_slope: np.ndarray
    baseline_curvature: np.ndarray

    detected_peak_position: np.ndarray
    initial_fwhm: np.ndarray

    fit_minimum: np.ndarray
    fit_maximum: np.ndarray

    fit_status: np.ndarray
    fitted_curves: np.ndarray | None = None

    def get_property(self, name: str) -> np.ndarray:
        """Return one mapped property by its public name."""
        if not hasattr(self, name):
            raise KeyError(f"Unknown fitted property: {name}")
        value = getattr(self, name)
        if value is None or name in {"fit_status", "fitted_curves"}:
            raise KeyError(f"Property is not a numeric map: {name}")
        return np.asarray(value)

@dataclass
class PixelSelection:
    """All raw and fitted information for one selected pixel."""
    row_index: int
    column_index: int
    x_position: float
    y_position: float
    raw_spectrum: np.ndarray
    fitted_spectrum: np.ndarray | None
    residual: np.ndarray | None
    fit_result: SingleFitResult

@dataclass
class ApplicationDataset:
    """Raw spectral data plus the results required by Window 2 and 3."""
    spectral_dataset: SpectralDataset
    fit_result_map: FitResultMap
    fit_model_name: str
    fit_settings: Mapping[str, Any] = field(default_factory=dict)
    source_files: Mapping[str, Path | str] = field(default_factory=dict)