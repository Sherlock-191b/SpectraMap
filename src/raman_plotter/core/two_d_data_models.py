from __future__ import annotations


from dataclasses import dataclass


import numpy as np


@dataclass
class SpectralPeakCandidate:
    """A detected or manually selected 2D spectral peak."""

    peak_id: int
    index: int
    x_position: float
    y_position: float
    prominence: float | None = None
    estimated_fwhm: float | None = None
    approved: bool = True
    manually_added: bool = False


@dataclass
class PeakDetectionSettings:
    """User-controlled 2D peak-detection settings."""

    minimum_prominence: float = 0.0
    minimum_distance_points: int = 1
    minimum_width_points: float = 1.0


@dataclass
class SpectralROI:
    """ROI configuration for the 2D spectral-imaging workflow."""

    start: float | None = None
    end: float | None = None
    active: bool = False


    def normalized_bounds(
        self,
    ) -> tuple[float, float] | None:
        """Return active ROI limits in increasing order."""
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


    def clear(self) -> None:
        """Disable and clear the ROI."""
        self.start = None
        self.end = None
        self.active = False


    def mask(
        self,
        x_values,
    ) -> np.ndarray:
        """Return a Boolean mask for the active ROI."""
        x = np.asarray(
            x_values,
            dtype=float,
        )

        bounds = self.normalized_bounds()

        if bounds is None:
            return np.ones(
                x.shape,
                dtype=bool,
            )

        start, end = bounds

        return (
            (x >= start)
            & (x <= end)
        )


@dataclass
class CalibrationMap:
    """Per-pixel spectral calibration results."""

    method: str
    reference_position: np.ndarray
    offset: np.ndarray
    status: np.ndarray
    error_message: np.ndarray | None = None


    def __post_init__(self):
        self.reference_position = np.asarray(
            self.reference_position,
            dtype=float,
        )

        self.offset = np.asarray(
            self.offset,
            dtype=float,
        )

        self.status = np.asarray(
            self.status,
            dtype=object,
        )

        if self.error_message is not None:
            self.error_message = np.asarray(
                self.error_message,
                dtype=object,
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
        return np.asarray(
            self.raw_spectral_axis,
            dtype=float,
        )


    @property
    def spectral_point_count(self) -> int:
        """Return the number of spectral values in one pixel spectrum."""
        return int(
            self.spectra.shape[-1]
        )


    @property
    def pixel_count(self) -> int:
        """Return the total number of spatial pixels."""
        return int(
            self.metadata.size_x
            * self.metadata.size_y
        )


    @property
    def spatial_shape(self) -> tuple[int, int]:
        """Return the spatial shape as (size_y, size_x)."""
        return (
            int(self.spectra.shape[0]),
            int(self.spectra.shape[1]),
        )


    @property
    def x_coordinates(self) -> np.ndarray:
        """Return regular spatial X coordinates for compatibility."""
        return np.tile(
            np.arange(
                self.metadata.size_x,
                dtype=float,
            ),
            (
                self.metadata.size_y,
                1,
            ),
        )


    @property
    def y_coordinates(self) -> np.ndarray:
        """Return regular spatial Y coordinates for compatibility."""
        return np.tile(
            np.arange(
                self.metadata.size_y,
                dtype=float,
            ).reshape(
                -1,
                1,
            ),
            (
                1,
                self.metadata.size_x,
            ),
        )