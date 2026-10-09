from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from ..core.two_d_data_models import (
    CalibratedSpectralDataset,
    CalibrationMap,
    SpectralPeakCandidate,
)


def _validate_spectrum(
    x_values,
    y_values,
):
    """Validate and normalize one pixel spectrum."""
    x = np.asarray(
        x_values,
        dtype=float,
    ).reshape(-1)

    y = np.asarray(
        y_values,
        dtype=float,
    ).reshape(-1)

    if x.size != y.size:
        raise ValueError(
            "Calibration X and Y arrays must have equal length."
        )

    if x.size < 5:
        raise ValueError(
            "At least five points are required for calibration."
        )

    if not np.all(np.isfinite(x)):
        raise ValueError(
            "Calibration X values must be finite."
        )

    if not np.all(np.isfinite(y)):
        raise ValueError(
            "Calibration Y values must be finite."
        )

    if np.all(np.diff(x) < 0):
        x = x[::-1]
        y = y[::-1]

    if not np.all(np.diff(x) > 0):
        raise ValueError(
            "Calibration X values must be strictly monotonic."
        )

    return x, y


def _fit_local_center(
    x_values,
    y_values,
    initial_index: int,
):
    """Refine a peak center using a local quadratic fit."""
    x, y = _validate_spectrum(
        x_values,
        y_values,
    )

    index = int(initial_index)

    half_window = 3

    start = max(
        0,
        index - half_window,
    )

    end = min(
        x.size,
        index + half_window + 1,
    )

    local_x = x[start:end]
    local_y = y[start:end]

    if local_x.size < 3:
        return float(
            x[index]
        )

    coefficients = np.polyfit(
        local_x,
        local_y,
        2,
    )

    curvature, slope, _ = coefficients

    if not np.isfinite(curvature) or curvature >= 0:
        return float(
            x[index]
        )

    center = -slope / (2.0 * curvature)

    if not (
        np.isfinite(center)
        and local_x[0] <= center <= local_x[-1]
    ):
        return float(
            x[index]
        )

    return float(center)


def find_strongest_full_spectrum_peak(
    x_values,
    y_values,
):
    """Find the strongest peak across the complete pixel spectrum."""
    x, y = _validate_spectrum(
        x_values,
        y_values,
    )

    baseline = float(
        np.percentile(
            y,
            10,
        )
    )

    signal = y - baseline

    indices, properties = find_peaks(
        signal,
        prominence=max(
            0.0,
            0.01 * float(np.ptp(signal)),
        ),
    )

    if indices.size == 0:
        index = int(
            np.argmax(signal)
        )

        return (
            _fit_local_center(
                x,
                y,
                index,
            ),
            float(
                properties.get(
                    "prominences",
                    [0.0],
                )[0]
                if properties
                else 0.0
            ),
        )

    heights = signal[indices]
    best = int(
        np.argmax(heights)
    )

    index = int(
        indices[best]
    )

    center = _fit_local_center(
        x,
        y,
        index,
    )

    prominence_values = properties.get(
        "prominences",
        np.zeros(indices.size),
    )

    return (
        center,
        float(
            prominence_values[best]
        ),
    )


def find_reference_peak_position(
    x_values,
    y_values,
    expected_position: float,
    tolerance: float,
):
    """Find and refine a known reference peak in one pixel."""
    x, y = _validate_spectrum(
        x_values,
        y_values,
    )

    expected_position = float(
        expected_position
    )

    tolerance = abs(
        float(tolerance)
    )

    search_mask = (
        (x >= expected_position - tolerance)
        & (x <= expected_position + tolerance)
    )

    if np.count_nonzero(search_mask) < 3:
        raise ValueError(
            "Reference search region contains too few points."
        )

    indices = np.flatnonzero(
        search_mask
    )

    local_y = y[indices]

    baseline = float(
        np.percentile(
            local_y,
            10,
        )
    )

    signal = local_y - baseline

    peaks, properties = find_peaks(
        signal,
        prominence=max(
            0.0,
            0.01 * float(np.ptp(signal)),
        ),
    )

    if peaks.size == 0:
        local_index = int(
            np.argmax(signal)
        )

        global_index = int(
            indices[local_index]
        )

        return _fit_local_center(
            x,
            y,
            global_index,
        )

    prominences = properties.get(
        "prominences",
        np.zeros(peaks.size),
    )

    closest_candidates = []

    for position, peak_index in enumerate(peaks):
        global_index = int(
            indices[peak_index]
        )

        distance = abs(
            x[global_index]
            - expected_position
        )

        closest_candidates.append(
            (
                distance,
                -float(
                    prominences[position]
                ),
                global_index,
            )
        )

    _, _, selected_index = min(
        closest_candidates
    )

    return _fit_local_center(
        x,
        y,
        selected_index,
    )


def create_empty_calibration_map(
    metadata,
    method: str,
) -> CalibrationMap:
    """Create empty per-pixel calibration arrays."""
    shape = (
        metadata.size_y,
        metadata.size_x,
    )

    return CalibrationMap(
        method=method,
        reference_position=np.full(
            shape,
            np.nan,
            dtype=float,
        ),
        offset=np.full(
            shape,
            np.nan,
            dtype=float,
        ),
        status=np.full(
            shape,
            "not_processed",
            dtype=object,
        ),
        error_message=np.full(
            shape,
            "",
            dtype=object,
        ),
    )


def calibrate_dataset(
    dataset,
    method: str,
    reference_peak: SpectralPeakCandidate | None = None,
    known_reference_position: float | None = None,
    search_tolerance: float = 15.0,
) -> CalibrationMap:
    """Calibrate every pixel independently."""
    method = str(
        method
    )

    result = create_empty_calibration_map(
        dataset.metadata,
        method,
    )

    x_raw = dataset.spectral_axis

    for row in range(
        dataset.metadata.size_y
    ):
        for column in range(
            dataset.metadata.size_x
        ):
            y_values = dataset.spectra[
                row,
                column,
                :,
            ]

            try:
                if method == "None / Raw relative axis":
                    result.reference_position[
                        row,
                        column,
                    ] = 0.0

                    result.offset[
                        row,
                        column,
                    ] = 0.0

                    result.status[
                        row,
                        column,
                    ] = "valid"

                elif method == "Rayleigh zero-reference":
                    position, _ = (
                        find_strongest_full_spectrum_peak(
                            x_raw,
                            y_values,
                        )
                    )

                    result.reference_position[
                        row,
                        column,
                    ] = position

                    result.offset[
                        row,
                        column,
                    ] = -position

                    result.status[
                        row,
                        column,
                    ] = "valid"

                elif method == "Known reference peak":
                    if (
                        reference_peak is None
                        or known_reference_position is None
                    ):
                        raise ValueError(
                            "A reference peak and known "
                            "position are required."
                        )

                    observed_position = (
                        find_reference_peak_position(
                            x_raw,
                            y_values,
                            reference_peak.x_position,
                            search_tolerance,
                        )
                    )

                    result.reference_position[
                        row,
                        column,
                    ] = observed_position

                    result.offset[
                        row,
                        column,
                    ] = (
                        float(
                            known_reference_position
                        )
                        - observed_position
                    )

                    result.status[
                        row,
                        column,
                    ] = "valid"

                else:
                    raise ValueError(
                        f"Unknown calibration method: {method}"
                    )

            except Exception as exc:
                result.status[
                    row,
                    column,
                ] = "failed"

                result.error_message[
                    row,
                    column,
                ] = str(exc)

    return result


def create_calibrated_fitting_dataset(
    dataset,
    calibration_map: CalibrationMap,
):
    """Create a per-pixel calibrated dataset without resampling."""
    from copy import deepcopy

    x_raw = np.asarray(
        dataset.spectral_axis,
        dtype=float,
    ).reshape(-1)

    spectra = np.asarray(
        dataset.spectra,
        dtype=float,
    )

    if spectra.ndim != 3:
        raise ValueError(
            "Dataset spectra must have shape "
            "(size_y, size_x, size_graph)."
        )

    calibrated_axes = np.repeat(
        x_raw.reshape(
            1,
            1,
            -1,
        ),
        dataset.metadata.size_y,
        axis=0,
    )

    calibrated_axes = np.repeat(
        calibrated_axes,
        dataset.metadata.size_x,
        axis=1,
    )

    for row in range(
        dataset.metadata.size_y
    ):
        for column in range(
            dataset.metadata.size_x
        ):
            if calibration_map.status[row, column] != "valid":
                continue

            offset = float(
                calibration_map.offset[
                    row,
                    column,
                ]
            )

            if not np.isfinite(offset):
                continue

            calibrated_axes[
                row,
                column,
                :,
            ] = x_raw + offset

    return CalibratedSpectralDataset(
        metadata=dataset.metadata,
        raw_spectral_axis=x_raw.copy(),
        calibrated_axes=calibrated_axes,
        spectra=dataset.spectra.copy(),
        calibration_map=calibration_map,
        source_files=dict(
            dataset.source_files
        ),
    )