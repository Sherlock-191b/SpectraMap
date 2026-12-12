# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import csv
from pathlib import Path

import numpy as np

from ..analysis.peak_evidence import benjamini_hochberg
from ..core.map_geometry import MapGeometry
from .metadata_writer import (
    build_column_descriptions,
    build_dataset_metadata,
    build_fit_metadata,
)


COLUMNS = [
    "x_index",
    "y_index",
    "x_position",
    "y_position",

    "peak_position",
    "peak_amplitude",
    "peak_intensity",
    "fwhm",
    "peak_area",

    "fit_residual",
    "r_squared",

    "baseline_type",
    "baseline",
    "baseline_slope",
    "baseline_curvature",

    "detected_peak_position",
    "initial_fwhm",

    "fit_minimum",
    "fit_maximum",

    "fit_status",
    "fit_source",
    "calibration_state",
    "mask_state",
    "review_message",

    "peak_position_error",
    "peak_amplitude_error",
    "fwhm_error",
    "peak_area_error",
    "mixing",
    "mixing_error",
    "peak_polarity",
    "detection_p_value",
    "detection_q_value",
]


MULTI_PEAK_COLUMNS = [
    "peak_index",
    "peak_label",
    *COLUMNS,
]


def _csv_value(value):
    """Convert unavailable or non-finite values to blank CSV fields."""
    if value is None:
        return ""

    if isinstance(
        value,
        (float, np.floating),
    ) and not np.isfinite(value):
        return ""

    return value

def _optional_value(
    fit_result_map,
    name: str,
    row: int,
    column: int,
):
    """Return one value from an optional result array, or blank."""
    array = getattr(fit_result_map, name, None)

    if array is None:
        return ""

    try:
        return _csv_value(array[row, column])
    except (IndexError, TypeError):
        return ""


def _detection_q_values(fit_result_map):
    """Return Benjamini-Hochberg q-values for a map, or None."""
    p_values = getattr(
        fit_result_map,
        "detection_p_value",
        None,
    )

    if p_values is None:
        return None

    return benjamini_hochberg(p_values)


def _q_value(detection_q, row: int, column: int):
    """Return one q-value, or blank when unavailable."""
    if detection_q is None:
        return ""

    try:
        return _csv_value(detection_q[row, column])
    except (IndexError, TypeError):
        return ""

def _get_user_mask(
    application_dataset,
) -> np.ndarray | None:
    """Return the current target-analysis mask when available."""
    masked_pixels = getattr(
        application_dataset,
        "masked_pixels",
        None,
    )

    if masked_pixels is None:
        return None

    masked_pixels = np.asarray(masked_pixels)

    if masked_pixels.ndim != 2:
        return None

    return masked_pixels.astype(bool)


def _is_masked(
    user_mask: np.ndarray | None,
    row: int,
    column: int,
) -> bool:
    """Return whether one pixel is masked."""
    if user_mask is None:
        return False

    try:
        return bool(user_mask[row, column])
    except (IndexError, TypeError):
        return False


def _get_error_message(
    fit_result_map,
    row: int,
    column: int,
) -> str:
    """Return the stored rejection or review message when available."""
    error_messages = getattr(
        fit_result_map,
        "error_message",
        None,
    )

    if error_messages is None:
        return ""

    try:
        message = error_messages[row, column]
    except (IndexError, TypeError):
        return ""

    if message is None:
        return ""

    return str(message).replace(
        "\n",
        " ",
    ).replace(
        "\r",
        " ",
    )


def _get_fit_source(
    fit_result_map,
    row: int,
    column: int,
) -> str:
    """Return whether a stored result is automatic or manually reviewed."""
    fit_sources = getattr(
        fit_result_map,
        "fit_source",
        None,
    )

    if fit_sources is None:
        return "automatic"

    try:
        source = fit_sources[row, column]
    except (IndexError, TypeError):
        return "automatic"

    if source is None:
        return "automatic"

    return str(source)


def build_result_row(
    dataset,
    fit_result_map,
    fit_settings,
    row: int,
    column: int,
    user_mask: np.ndarray | None = None,
    calibration_state: str = "raw",
    geometry=None,
    detection_q=None,
) -> dict:
    """Build one complete exported record for one spatial pixel."""
    masked = _is_masked(
        user_mask,
        row,
        column,
    )

    if geometry is None:
        geometry = MapGeometry.from_metadata(dataset.metadata)

    x_position, y_position = geometry.pixel_center(row, column)

    return {
        "x_index": column,
        "y_index": row,

        "x_position": _csv_value(x_position),
        "y_position": _csv_value(y_position),

        "peak_position": _csv_value(
            fit_result_map.peak_position[row, column]
        ),
        "peak_amplitude": _csv_value(
            fit_result_map.peak_amplitude[row, column]
        ),
        "peak_intensity": _csv_value(
            fit_result_map.peak_intensity[row, column]
        ),
        "fwhm": _csv_value(
            fit_result_map.fwhm[row, column]
        ),
        "peak_area": _csv_value(
            fit_result_map.peak_area[row, column]
        ),

        "fit_residual": _csv_value(
            fit_result_map.fit_residual[row, column]
        ),
        "r_squared": _csv_value(
            fit_result_map.r_squared[row, column]
        ),

        "baseline_type": str(
            fit_settings.get("baseline_type", "Unknown")
        ),
        "baseline": _csv_value(
            fit_result_map.baseline[row, column]
        ),
        "baseline_slope": _csv_value(
            fit_result_map.baseline_slope[row, column]
        ),
        "baseline_curvature": _csv_value(
            fit_result_map.baseline_curvature[row, column]
        ),

        "detected_peak_position": _csv_value(
            fit_result_map.detected_peak_position[row, column]
        ),
        "initial_fwhm": _csv_value(
            fit_result_map.initial_fwhm[row, column]
        ),

        "fit_minimum": _csv_value(
            fit_result_map.fit_minimum[row, column]
        ),
        "fit_maximum": _csv_value(
            fit_result_map.fit_maximum[row, column]
        ),

        "fit_status": str(
            fit_result_map.fit_status[row, column]
        ),
        "fit_source": _get_fit_source(
            fit_result_map,
            row,
            column,
        ),
        "calibration_state": calibration_state,
        "mask_state": (
            "masked"
            if masked
            else "not masked"
        ),
        "review_message": _get_error_message(
            fit_result_map,
            row,
            column,
        ),

        "peak_position_error": _optional_value(
            fit_result_map, "peak_position_error", row, column
        ),
        "peak_amplitude_error": _optional_value(
            fit_result_map, "peak_amplitude_error", row, column
        ),
        "fwhm_error": _optional_value(
            fit_result_map, "fwhm_error", row, column
        ),
        "peak_area_error": _optional_value(
            fit_result_map, "peak_area_error", row, column
        ),
        "mixing": _optional_value(
            fit_result_map, "mixing", row, column
        ),
        "mixing_error": _optional_value(
            fit_result_map, "mixing_error", row, column
        ),
        "peak_polarity": _optional_value(
            fit_result_map, "peak_polarity", row, column
        ),
        "detection_p_value": _optional_value(
            fit_result_map, "detection_p_value", row, column
        ),
        "detection_q_value": _q_value(
            detection_q,
            row,
            column,
        ),
    }


def build_multi_peak_result_row(
    dataset,
    fit_result_map,
    fit_settings,
    peak_index: int,
    peak_label: str,
    row: int,
    column: int,
    user_mask: np.ndarray | None = None,
    calibration_state: str = "raw",
    geometry=None,
    detection_q=None,
) -> dict:
    """Build one exported record for one pixel and one selected peak."""
    result_row = build_result_row(
        dataset,
        fit_result_map,
        fit_settings,
        row,
        column,
        user_mask=user_mask,
        calibration_state=calibration_state,
        geometry=geometry,
        detection_q=detection_q,
    )

    return {
        "peak_index": peak_index,
        "peak_label": peak_label,
        **result_row,
    }


def export_complete_csv(
    output_path,
    application_dataset,
) -> Path:
    """Export metadata and one full fitted-parameter row per map pixel."""
    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset = (
        application_dataset.spectral_dataset
    )

    fit_map = (
        application_dataset.fit_result_map
    )

    fit_settings = dict(
        application_dataset.fit_settings or {}
    )

    user_mask = _get_user_mask(
        application_dataset
    )

    calibration_state = (
        "calibrated"
        if application_dataset.is_calibrated
        else "raw"
    )

    geometry = MapGeometry.from_metadata(dataset.metadata)
    detection_q = _detection_q_values(fit_map)

    metadata_lines = build_dataset_metadata(
        application_dataset
    )

    metadata_lines.extend(
        build_fit_metadata(
            fit_map,
            application_dataset.fit_model_name,
            fit_settings,
        )
    )

    metadata_lines.extend(
        build_column_descriptions(
            dataset.metadata
        )
    )

    metadata_lines.extend(
        [
            "# fit_source: automatic, deconvolution, or manual",
            "# calibration_state: raw or calibrated",
            "# mask_state: not masked or masked",
            "# review_message: automatic rejection or review message",
            "# x_position, y_position: pixel-centre position from the header (scan units)",
            "# *_error columns: 1-sigma fit uncertainty (blank when unavailable)",
            "# mixing: Lorentzian fraction (0 to 1) for Pseudo-Voigt components, blank otherwise",
            "# peak_polarity: 1 for a peak, -1 for a dip",
            "# detection_p_value: evidence for a real peak in the ROI (smaller is stronger)",
            "# detection_q_value: false-discovery-rate adjusted p-value over the whole map",
        ]
    )

    try:
        with path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as handle:
            for line in metadata_lines:
                handle.write(f"{line}\n")

            handle.write("\n\n\n")

            writer = csv.DictWriter(
                handle,
                fieldnames=COLUMNS,
                lineterminator="\n",
            )

            writer.writeheader()

            for row in range(
                dataset.metadata.size_y
            ):
                for column in range(
                    dataset.metadata.size_x
                ):
                    writer.writerow(
                        build_result_row(
                            dataset,
                            fit_map,
                            fit_settings,
                            row,
                            column,
                            user_mask=user_mask,
                            calibration_state=calibration_state,
                            geometry=geometry,
                            detection_q=detection_q,
                        )
                    )

    except OSError as exc:
        raise OSError(
            "Could not export CSV to "
            f"{path}"
        ) from exc

    return path


def export_multi_peak_csv(
    output_path,
    application_dataset,
) -> Path:
    """Export one fitted-parameter record for every pixel and approved peak."""
    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    peak_result_maps = (
        application_dataset.peak_result_maps
    )

    if not peak_result_maps:
        raise ValueError(
            "No multi-peak fitting results are "
            "available for export."
        )

    dataset = (
        application_dataset.spectral_dataset
    )

    fit_settings = dict(
        application_dataset.fit_settings or {}
    )

    user_mask = _get_user_mask(
        application_dataset
    )

    calibration_state = (
        "calibrated"
        if application_dataset.is_calibrated
        else "raw"
    )

    geometry = MapGeometry.from_metadata(dataset.metadata)

    peak_labels = list(
        application_dataset.peak_labels
    )

    while len(peak_labels) < len(
        peak_result_maps
    ):
        peak_labels.append(
            f"Peak {len(peak_labels) + 1}"
        )

    try:
        with path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as handle:
            metadata_lines = build_dataset_metadata(
                application_dataset
            )

            metadata_lines.extend(
                build_fit_metadata(
                    peak_result_maps[0],
                    application_dataset.fit_model_name,
                    fit_settings,
                )
            )

            metadata_lines.extend(
                build_column_descriptions(dataset.metadata)
            )

            metadata_lines.extend(
                [
                    "# One row holds one spatial pixel and one fitted peak or component.",
                    "# peak_index: zero-based index of the peak or component",
                    "# peak_label: name of the peak or component",
                    "# fit_source: automatic, deconvolution, or manual",
                    "# calibration_state: raw or calibrated",
                    "# mask_state: not masked or masked",
                    "# review_message: automatic rejection or review message",
                    "# x_position, y_position: pixel-centre position from the header (scan units)",
                    "# *_error columns: 1-sigma fit uncertainty (blank when unavailable)",
                    "# detection_p_value: evidence for a real peak in the ROI (smaller is stronger)",
                    "# detection_q_value: false-discovery-rate adjusted p-value over the whole map",
                ]
            )

            for line in metadata_lines:
                handle.write(f"{line}\n")

            handle.write("\n\n\n")

            writer = csv.DictWriter(
                handle,
                fieldnames=MULTI_PEAK_COLUMNS,
                lineterminator="\n",
            )

            writer.writeheader()

            for peak_index, fit_result_map in enumerate(
                peak_result_maps
            ):
                peak_label = peak_labels[
                    peak_index
                ]

                detection_q = _detection_q_values(
                    fit_result_map
                )

                for row in range(
                    dataset.metadata.size_y
                ):
                    for column in range(
                        dataset.metadata.size_x
                    ):
                        writer.writerow(
                            build_multi_peak_result_row(
                                dataset,
                                fit_result_map,
                                fit_settings,
                                peak_index,
                                peak_label,
                                row,
                                column,
                                user_mask=user_mask,
                                calibration_state=calibration_state,
                                geometry=geometry,
                                detection_q=detection_q,
                            )
                        )

    except OSError as exc:
        raise OSError(
            "Could not export multi-peak CSV to "
            f"{path}"
        ) from exc

    return path