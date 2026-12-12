# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Data models for the 2D plotter (spectral maps)."""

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
        return self.size_x * self.size_y * self.size_graph

    @property
    def scan_extent(self) -> tuple[float, float, float, float]:
        """Return an image extent starting at zero.

        Kept for older modules. MapGeometry is the source of truth for
        physical positions.
        """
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

    source_files: Mapping[str, Path | str] = field(default_factory=dict)


@dataclass
class CalibrationMap:
    """Per-pixel spectral calibration results."""

    method: str
    reference_position: np.ndarray
    offset: np.ndarray
    status: np.ndarray
    error_message: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.reference_position = np.asarray(
            self.reference_position, dtype=float
        )
        self.offset = np.asarray(self.offset, dtype=float)
        self.status = np.asarray(self.status, dtype=object)

        if self.error_message is not None:
            self.error_message = np.asarray(
                self.error_message, dtype=object
            )


@dataclass
class TwoDCalibrationSettings:
    """Settings for per-pixel calibration."""

    method: str = "None / Raw relative axis"
    reference_peak_id: int | None = None
    known_reference_position: float | None = None
    search_tolerance: float = 15.0
    minimum_prominence_ratio: float = 0.01
    minimum_width_points: float = 1.0


@dataclass
class CalibratedSpectralDataset:
    """Per-pixel calibrated spectra and calibration metadata."""

    metadata: object
    raw_spectral_axis: np.ndarray
    calibrated_axes: np.ndarray
    spectra: np.ndarray
    calibration_map: object
    source_files: dict | None = None

    @property
    def spectral_axis(self) -> np.ndarray:
        """Return the raw/common spectral axis for interface compatibility."""
        return np.asarray(self.raw_spectral_axis, dtype=float)

    @property
    def spectral_point_count(self) -> int:
        """Return the number of spectral values in one pixel spectrum."""
        return int(self.spectra.shape[-1])

    @property
    def pixel_count(self) -> int:
        """Return the total number of spatial pixels."""
        return int(self.metadata.size_x * self.metadata.size_y)

    @property
    def spatial_shape(self) -> tuple[int, int]:
        """Return the spatial shape as (size_y, size_x)."""
        return (int(self.spectra.shape[0]), int(self.spectra.shape[1]))

    @property
    def x_coordinates(self) -> np.ndarray:
        """Return pixel-index X coordinates (not physical positions)."""
        return np.tile(
            np.arange(self.metadata.size_x, dtype=float),
            (self.metadata.size_y, 1),
        )

    @property
    def y_coordinates(self) -> np.ndarray:
        """Return pixel-index Y coordinates (not physical positions)."""
        return np.tile(
            np.arange(self.metadata.size_y, dtype=float).reshape(-1, 1),
            (1, self.metadata.size_x),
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
    error_message: np.ndarray | None = None
    fit_source: np.ndarray | None = None

    components: list | None = None
    baseline_mode: str | None = None

    detection_p_value: np.ndarray | None = None
    detection_score: np.ndarray | None = None

    peak_position_error: np.ndarray | None = None
    peak_amplitude_error: np.ndarray | None = None
    fwhm_error: np.ndarray | None = None

    # Declared here so every map carries them, instead of gaining them
    # later through dynamic attributes.
    peak_area_error: np.ndarray | None = None
    mixing: np.ndarray | None = None
    mixing_error: np.ndarray | None = None
    peak_polarity: np.ndarray | None = None
    total_fitted_curves: np.ndarray | None = None
    calibration_status: np.ndarray | None = None
    roi_minimum: float | None = None
    roi_maximum: float | None = None
    component_labeling: str | None = None

    _NON_NUMERIC = frozenset(
        {
            "fit_status",
            "fitted_curves",
            "total_fitted_curves",
            "error_message",
            "fit_source",
            "calibration_status",
            "components",
            "baseline_mode",
            "component_labeling",
        }
    )

    def get_property(self, name: str) -> np.ndarray:
        """Return one mapped numeric property by its public name."""
        if not hasattr(self, name):
            raise KeyError(f"Unknown fitted property: {name}")

        value = getattr(self, name)

        if value is None or name in self._NON_NUMERIC:
            raise KeyError(f"Property is not a numeric map: {name}")

        return np.asarray(value)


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
    fit_source: str = "automatic"

    peak_position_error: float | None = None
    peak_amplitude_error: float | None = None
    fwhm_error: float | None = None

    peak_area_error: float | None = None
    mixing: float | None = None
    mixing_error: float | None = None
    peak_polarity: int | None = None
    calibration_status: str | None = None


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
    """Raw spectral data plus the results required by Windows 2 and 3."""

    spectral_dataset: SpectralDataset

    fit_result_map: FitResultMap

    fit_model_name: str

    fit_settings: Mapping[str, Any] = field(default_factory=dict)

    source_files: Mapping[str, Path | str] = field(default_factory=dict)

    is_calibrated: bool = False

    calibrated_dataset: object | None = None

    peak_result_maps: list[FitResultMap] = field(default_factory=list)

    peak_labels: list[str] = field(default_factory=list)

    @property
    def active_dataset(self) -> object:
        """Return the calibrated dataset when calibration is applied."""
        if self.is_calibrated and self.calibrated_dataset is not None:
            return self.calibrated_dataset

        return self.spectral_dataset