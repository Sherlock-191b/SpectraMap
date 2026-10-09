from __future__ import annotations



from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any



import numpy as np




@dataclass
class HeaderMetadata:
    """Metadata describing the complete spectral map."""


    size_x: int
    size_y: int
    size_graph: int


    scan_width: float
    scan_height: float


    scan_origin_x: float
    scan_origin_y: float
    scan_origin_z: float


    scan_unit: str
    x_axis_unit: str
    data_unit: str



    @property
    def pixel_count(self) -> int:
        """Return the total number of spatial pixels."""
        return self.size_x * self.size_y


    @property
    def expected_y_values(self) -> int:
        """Return the expected number of values in the flat Y-data file."""
        return (
            self.size_x
            * self.size_y
            * self.size_graph
        )


    @property
    def scan_extent(
        self,
    ) -> tuple[float, float, float, float]:
        """Return the Matplotlib image extent in physical scan coordinates."""
        return (
            0.0,
            float(self.scan_width),
            0.0,
            float(self.scan_height),
        )




@dataclass
class SpectralDataset:
    """Raw spectral data for every spatial pixel."""


    metadata: HeaderMetadata


    spectral_axis: np.ndarray


    spectra: np.ndarray


    x_coordinates: np.ndarray
    y_coordinates: np.ndarray


    source_files: Mapping[
        str,
        Path | str,
    ] = field(
        default_factory=dict
    )



    @property
    def spectral_point_count(self) -> int:
        """Return the number of spectral points in each spectrum."""
        return int(
            self.spectra.shape[-1]
        )




@dataclass
class CalibratedSpectralDataset:
    """Per-pixel calibrated spectral axes and calibrated spectra."""


    metadata: HeaderMetadata


    spectral_axis: np.ndarray


    spectra: np.ndarray


    calibrated_axes: np.ndarray


    x_coordinates: np.ndarray
    y_coordinates: np.ndarray


    source_files: Mapping[
        str,
        Path | str,
    ] = field(
        default_factory=dict
    )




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



    def get_property(
        self,
        name: str,
    ) -> np.ndarray:
        """Return one mapped property by its public name."""
        if not hasattr(
            self,
            name,
        ):
            raise KeyError(
                "Unknown fitted property: "
                f"{name}"
            )


        value = getattr(
            self,
            name,
        )


        if (
            value is None
            or name
            in {
                "fit_status",
                "fitted_curves",
            }
        ):
            raise KeyError(
                "Property is not a numeric map: "
                f"{name}"
            )


        return np.asarray(
            value
        )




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
class PixelSelection:
    """Data required by Window 3 for one selected spatial pixel."""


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


    fit_settings: Mapping[str, Any] = field(
        default_factory=dict
    )


    source_files: Mapping[
        str,
        Path | str,
    ] = field(
        default_factory=dict
    )


    is_calibrated: bool = False


    calibrated_dataset: object | None = None


    peak_result_maps: list[FitResultMap] = field(
        default_factory=list
    )


    peak_labels: list[str] = field(
        default_factory=list
    )