from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from ..core.two_d_data_models import (
    CalibratedSpectralDataset,
    CalibrationMap,
    SpectralPeakCandidate,
)


def _validate_spectrum(x_values, y_values):
    """Validate and normalize one pixel spectrum."""
    x = np.asarray(x_values, dtype=float).reshape(-1)
    y = np.asarray(y_values, dtype=float).reshape(-1)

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
    x, y = _validate_spectrum(x_values, y_values)

    index = int(initial_index)
    half_window = 3

    start = max(0, index - half_window)
    end = min(x.size, index + half_window + 1)

    local_x = x[start:end]
    local_y = y[start:end]

    if local_x.size < 3:
        return float(x[index])

    coefficients = np.polyfit(
        local_x,
        local_y,
        2,
    )

    curvature, slope, _ = coefficients

    if not np.isfinite(curvature) or curvature >= 0:
        return float(x[index])

    center = -slope / (2.0 * curvature)

    if not (
        np.isfinite(center)
        and local_x[0] <= center <= local_x[-1]
    ):
        return float(x[index])

    return float(center)


def find_strongest_full_spectrum_peak(
    x_values,
    y_values,
):
    """Find the strongest peak across the complete pixel spectrum."""
    x, y = _validate_spectrum(x_values, y_values)

    baseline = float(np.percentile(y, 10))
    signal = y - baseline

    indices, properties = find_peaks(
        signal,
        prominence=max(
            0.0,
            0.01 * float(np.ptp(signal)),
        ),
    )

    if indices.size == 0:
        index = int(np.argmax(signal))

        return (
            _fit_local_center(x, y, index),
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
    best = int(np.argmax(heights))
    index = int(indices[best])

    center = _fit_local_center(x, y, index)

    prominence_values = properties.get(
        "prominences",
        np.zeros(indices.size),
    )

    return (
        center,
        float(prominence_values[best]),
    )


def find_reference_peak_position(
    x_values,
    y_values,
    expected_position: float,
    tolerance: float,
):
    """Find and refine a known reference peak in one pixel."""
    x, y = _validate_spectrum(x_values, y_values)

    expected_position = float(expected_position)
    tolerance = abs(float(tolerance))

    search_mask = (
        (x >= expected_position - tolerance)
        & (x <= expected_position + tolerance)
    )

    if np.count_nonzero(search_mask) < 3:
        raise ValueError(
            "Reference search region contains too few points."
        )

    indices = np.flatnonzero(search_mask)
    local_y = y[indices]

    baseline = float(np.percentile(local_y, 10))
    signal = local_y - baseline

    peaks, properties = find_peaks(
        signal,
        prominence=max(
            0.0,
            0.01 * float(np.ptp(signal)),
        ),
    )

    if peaks.size == 0:
        local_index = int(np.argmax(signal))
        global_index = int(indices[local_index])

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
        global_index = int(indices[peak_index])

        distance = abs(
            x[global_index] - expected_position
        )

        closest_candidates.append(
            (
                distance,
                -float(prominences[position]),
                global_index,
            )
        )

    _, _, selected_index = min(closest_candidates)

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
    shape = (metadata.size_y, metadata.size_x)

    return CalibrationMap(
        method=method,
        reference_position=np.full(
            shape,
            np.nan,
            dtype=float,
        ),
        offset=np.full(shape, np.nan, dtype=float),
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


def find_reference_peak_in_range(
    x_values,
    y_values,
    reference_minimum: float,
    reference_maximum: float,
    *,
    minimum_prominence_ratio: float = 0.01,
    minimum_width_points: float = 1.0,
    minimum_reference_snr: float = 5.0,
    ambiguity_prominence_ratio: float = 0.8,
) -> float:
    """Find one supported reference band inside a raw-axis interval."""
    x, y = _validate_spectrum(x_values, y_values)

    lower = float(reference_minimum)
    upper = float(reference_maximum)

    if not (
        np.isfinite(lower)
        and np.isfinite(upper)
        and lower < upper
    ):
        raise ValueError(
            "Reference minimum must be finite and less than "
            "reference maximum."
        )

    prominence_ratio = float(minimum_prominence_ratio)
    width_points = float(minimum_width_points)
    snr_threshold = float(minimum_reference_snr)
    ambiguity_ratio = float(ambiguity_prominence_ratio)

    if not (
        np.isfinite(prominence_ratio)
        and 0.0 <= prominence_ratio <= 1.0
    ):
        raise ValueError(
            "Minimum prominence ratio must lie between 0 and 1."
        )

    if not (
        np.isfinite(width_points) and width_points > 0.0
    ):
        raise ValueError(
            "Minimum reference width must be positive."
        )

    if not (
        np.isfinite(snr_threshold) and snr_threshold > 0.0
    ):
        raise ValueError(
            "Minimum reference SNR must be positive."
        )

    if not (
        np.isfinite(ambiguity_ratio)
        and 0.0 < ambiguity_ratio <= 1.0
    ):
        raise ValueError(
            "Ambiguity prominence ratio must lie in (0, 1]."
        )

    mask = (x >= lower) & (x <= upper)

    local_x = x[mask]
    local_y = y[mask]

    if local_x.size < 7:
        raise ValueError(
            "Reference interval must contain at least seven "
            "spectral samples."
        )

    edge_count = max(
        2,
        min(local_x.size // 5, 10),
    )

    edge_x = np.concatenate(
        (
            local_x[:edge_count],
            local_x[-edge_count:],
        )
    )
    edge_y = np.concatenate(
        (
            local_y[:edge_count],
            local_y[-edge_count:],
        )
    )

    x_origin = float(np.mean(local_x))

    slope, intercept = np.polyfit(
        edge_x - x_origin,
        edge_y,
        1,
    )

    baseline = intercept + slope * (
        local_x - x_origin
    )
    signal = local_y - baseline

    differences = np.diff(signal)
    difference_median = float(np.median(differences))
    difference_mad = float(
        np.median(
            np.abs(
                differences - difference_median
            )
        )
    )

    numerical_floor = (
        np.finfo(float).eps
        * max(
            1.0,
            float(np.max(np.abs(local_y))),
        )
    )

    noise = max(
        1.4826 * difference_mad / np.sqrt(2.0),
        numerical_floor,
    )

    dynamic_range = float(np.ptp(signal))

    required_prominence = max(
        prominence_ratio * dynamic_range,
        snr_threshold * noise,
    )

    peaks, properties = find_peaks(
        signal,
        prominence=required_prominence,
        width=width_points,
    )

    if peaks.size == 0:
        raise ValueError(
            "No supported reference peak was detected inside "
            "the specified interval."
        )

    prominences = np.asarray(
        properties["prominences"],
        dtype=float,
    )

    ranking = np.argsort(prominences)[::-1]
    best = int(ranking[0])

    if ranking.size > 1:
        second = int(ranking[1])

        if (
            prominences[second]
            >= ambiguity_ratio * prominences[best]
        ):
            raise ValueError(
                "Reference interval contains competing peaks. "
                "Choose a narrower interval containing one "
                "reference band."
            )

    peak_index = int(peaks[best])

    if (
        peak_index < 3
        or peak_index > local_x.size - 4
    ):
        raise ValueError(
            "Reference peak is too close to the search boundary. "
            "Expand or reposition the reference interval."
        )

    center = _fit_local_center(
        local_x,
        signal,
        peak_index,
    )

    if not (
        np.isfinite(center)
        and lower <= center <= upper
    ):
        raise ValueError(
            "Refined reference center lies outside the search interval."
        )

    return float(center)


def calibrate_dataset(
    dataset,
    method: str,
    reference_peak: SpectralPeakCandidate | None = None,
    known_reference_position: float | None = None,
    search_tolerance: float = 15.0,
    *,
    reference_minimum: float | None = None,
    reference_maximum: float | None = None,
    minimum_prominence_ratio: float = 0.01,
    minimum_width_points: float = 1.0,
    minimum_reference_snr: float = 5.0,
    ambiguity_prominence_ratio: float = 0.8,
    maximum_absolute_offset: float | None = None,
) -> CalibrationMap:
    """Calculate independent per-pixel spectral-axis offsets.

    Reference bounds are expressed on the original raw axis.
    The legacy reference_peak interface remains supported.
    """
    method = str(method)

    supported_methods = {
        "None / Raw relative axis",
        "Rayleigh zero-reference",
        "Known reference peak",
        "Known reference within a range",
    }

    if method not in supported_methods:
        raise ValueError(
            f"Unknown calibration method: {method}"
        )

    known_reference_mode = method in {
        "Known reference peak",
        "Known reference within a range",
    }

    range_supplied = (
        reference_minimum is not None
        or reference_maximum is not None
    )

    lower = None
    upper = None

    if range_supplied:
        if (
            reference_minimum is None
            or reference_maximum is None
        ):
            raise ValueError(
                "Supply both reference minimum and reference maximum."
            )

        lower = float(reference_minimum)
        upper = float(reference_maximum)

    elif method == "Known reference peak":
        if reference_peak is None:
            raise ValueError(
                "A reference peak is required."
            )

        raw_position = float(
            getattr(
                reference_peak,
                "raw_x_position",
                reference_peak.x_position,
            )
        )

        tolerance = abs(float(search_tolerance))

        if not (
            np.isfinite(raw_position)
            and np.isfinite(tolerance)
            and tolerance > 0.0
        ):
            raise ValueError(
                "Legacy reference position or search tolerance is invalid."
            )

        lower = raw_position - tolerance
        upper = raw_position + tolerance

    if lower is not None:
        if not (
            np.isfinite(lower)
            and np.isfinite(upper)
            and lower < upper
        ):
            raise ValueError(
                "Reference minimum must be less than reference maximum."
            )

    known_position = None

    if known_reference_mode:
        if known_reference_position is None:
            raise ValueError(
                "Enter the known reference position."
            )

        known_position = float(
            known_reference_position
        )

        if not np.isfinite(known_position):
            raise ValueError(
                "Known reference position must be finite."
            )

    offset_limit = None

    if maximum_absolute_offset is not None:
        offset_limit = float(
            maximum_absolute_offset
        )

        if not (
            np.isfinite(offset_limit)
            and offset_limit > 0.0
        ):
            raise ValueError(
                "Maximum absolute offset must be positive."
            )

    x_raw = np.asarray(
        dataset.spectral_axis,
        dtype=float,
    ).reshape(-1)

    spectra = np.asarray(
        dataset.spectra,
        dtype=float,
    )

    expected_shape = (
        dataset.metadata.size_y,
        dataset.metadata.size_x,
        x_raw.size,
    )

    if spectra.shape != expected_shape:
        raise ValueError(
            "Spectral data shape does not match metadata "
            "and the raw spectral axis."
        )

    if lower is not None:
        points_in_range = int(
            np.count_nonzero(
                (x_raw >= lower) & (x_raw <= upper)
            )
        )

        if points_in_range < 7:
            raise ValueError(
                "Reference interval must contain at least seven "
                "spectral samples."
            )

    result = create_empty_calibration_map(
        dataset.metadata,
        method,
    )

    for row in range(dataset.metadata.size_y):
        for column in range(
            dataset.metadata.size_x
        ):
            y_values = spectra[
                row, column, :
            ]

            try:
                if method == "None / Raw relative axis":
                    position = 0.0
                    offset = 0.0

                elif method == "Rayleigh zero-reference":
                    if lower is not None:
                        position = (
                            find_reference_peak_in_range(
                                x_raw,
                                y_values,
                                lower,
                                upper,
                                minimum_prominence_ratio=(
                                    minimum_prominence_ratio
                                ),
                                minimum_width_points=(
                                    minimum_width_points
                                ),
                                minimum_reference_snr=(
                                    minimum_reference_snr
                                ),
                                ambiguity_prominence_ratio=(
                                    ambiguity_prominence_ratio
                                ),
                            )
                        )
                    else:
                        position, _ = (
                            find_strongest_full_spectrum_peak(
                                x_raw,
                                y_values,
                            )
                        )

                    offset = -float(position)

                else:
                    if lower is None or upper is None:
                        raise ValueError(
                            "A reference interval is required."
                        )

                    position = (
                        find_reference_peak_in_range(
                            x_raw,
                            y_values,
                            lower,
                            upper,
                            minimum_prominence_ratio=(
                                minimum_prominence_ratio
                            ),
                            minimum_width_points=(
                                minimum_width_points
                            ),
                            minimum_reference_snr=(
                                minimum_reference_snr
                            ),
                            ambiguity_prominence_ratio=(
                                ambiguity_prominence_ratio
                            ),
                        )
                    )

                    offset = (
                        known_position
                        - float(position)
                    )

                if not (
                    np.isfinite(position)
                    and np.isfinite(offset)
                ):
                    raise ValueError(
                        "Reference center or calibration offset "
                        "is non-finite."
                    )

                if (
                    offset_limit is not None
                    and abs(offset) > offset_limit
                ):
                    raise ValueError(
                        "Estimated offset exceeds the configured "
                        "maximum absolute offset."
                    )

                result.reference_position[
                    row, column
                ] = position
                result.offset[row, column] = offset
                result.status[row, column] = "valid"

            except (
                ValueError,
                RuntimeError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as exc:
                result.status[row, column] = "failed"
                result.error_message[
                    row, column
                ] = str(exc)

    return result


def create_calibrated_fitting_dataset(
    dataset,
    calibration_map: CalibrationMap,
):
    """Create a per-pixel calibrated dataset without resampling."""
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
        x_raw.reshape(1, 1, -1),
        dataset.metadata.size_y,
        axis=0,
    )

    calibrated_axes = np.repeat(
        calibrated_axes,
        dataset.metadata.size_x,
        axis=1,
    )

    for row in range(dataset.metadata.size_y):
        for column in range(
            dataset.metadata.size_x
        ):
            if (
                calibration_map.status[row, column]
                != "valid"
            ):
                continue

            offset = float(
                calibration_map.offset[
                    row, column
                ]
            )

            if not np.isfinite(offset):
                continue

            calibrated_axes[
                row, column, :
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