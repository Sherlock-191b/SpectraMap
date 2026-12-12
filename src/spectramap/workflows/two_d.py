# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""A complete 2D map analysis without the graphical interface.

Load a map, calibrate every pixel against a reference line, fit target
peaks with the statistical peak-evidence test, and export the results. The
steps use the same analysis functions and settings as the interactive
workbench.
"""

from __future__ import annotations

import contextlib
import io
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import __version__
from ..analysis.fit_worker import fit_dataset_for_peaks
from ..analysis.peak_evidence import benjamini_hochberg
from ..analysis.two_d_calibration import (
    calibrate_dataset,
    create_calibrated_fitting_dataset,
)
from ..analysis.two_d_peak_detection import detect_roi_peaks
from ..core.constants import DEFAULT_DPI, DEFAULT_PEAK_DIRECTION
from ..core.errors import CalibrationError, FileDetectionError, FitError
from ..core.two_d_models import ApplicationDataset
from ..data.data_loader import load_complete_dataset
from ..data.file_detector import detect_files
from ..export.csv_exporter import export_complete_csv, export_multi_peak_csv
from ..export.figure_saver import save_figure
from ..export.one_d_fit_exporter import _json_safe
from ..visualization.map_figure import make_heatmap_figure
from ..visualization.quantity_labels import QUANTITY_LABELS
from .one_d import _safe_stem

CALIBRATION_METHOD = "Known reference within a range"

DEFAULT_FIT_SETTINGS = {
    "fast_mode": True,
    "maximum_fev": 4000,
    "local_window_multiplier": 3.0,
    "minimum_r_squared": 0.85,
    "minimum_peak_prominence_ratio": 0.05,
    "minimum_peak_width_points": 1.5,
    "minimum_local_fit_points": 9,
    "store_fitted_curves": True,
    "return_fitted_curve": True,
}

SUMMARY_Q_LIMIT = 0.01
SUMMARY_PROPERTIES = ("peak_position", "fwhm", "peak_amplitude", "peak_area", "r_squared")
DEFAULT_FIGURE_QUANTITIES = ("peak_position", "fwhm", "peak_amplitude", "r_squared")


def load_map(header_path, x_path, y_path, ordering: str = "spectrum_per_pixel"):
    """Load a map from its header, X-axis and Y-data files."""
    return load_complete_dataset(header_path, x_path, y_path, ordering)


def load_map_folder(folder, ordering: str = "spectrum_per_pixel"):
    """Find the three map files in a folder by their content and load them."""
    detection = detect_files(folder)

    if not detection.is_complete:
        problems = "; ".join(detection.warnings) or (
            "the header, X-axis and Y-data files were not all found"
        )

        raise FileDetectionError(
            f"Could not identify the map files in {folder}: {problems}"
        )

    return load_map(
        detection.header_path, detection.x_path, detection.y_path, ordering
    )


def calibrate_map(dataset, known_position: float, reference_range):
    """Calibrate every pixel so the reference line sits at known_position.

    reference_range is the (low, high) interval of the raw axis that holds
    the reference line, for example the silicon line near 520.7 cm-1. The
    spectra are not resampled: each pixel gets its own axis offset.
    Returns (calibration map, calibrated dataset).
    """
    calibration_map = calibrate_dataset(
        dataset,
        CALIBRATION_METHOD,
        known_reference_position=float(known_position),
        reference_minimum=float(reference_range[0]),
        reference_maximum=float(reference_range[1]),
    )

    valid = int(np.count_nonzero(calibration_map.status == "valid"))

    if valid == 0:
        raise CalibrationError("Calibration did not produce any valid pixels.")

    return calibration_map, create_calibrated_fitting_dataset(
        dataset, calibration_map
    )


def _normalized_roi(roi) -> tuple[float, float]:
    low, high = float(roi[0]), float(roi[1])

    if not (np.isfinite(low) and np.isfinite(high)):
        raise ValueError("The ROI bounds must be finite numbers.")

    if low == high:
        raise ValueError("The ROI must have a non-zero width.")

    return min(low, high), max(low, high)


def _representative_spectrum(dataset):
    """Return the raw axis and the mean spectrum of all pixels.

    For a calibrated dataset every pixel is shifted onto the raw axis before
    averaging. This is used only to find a target peak; the fits use each
    pixel's own calibrated axis and unmodified intensities.
    """
    spectra = np.asarray(dataset.spectra, dtype=float)
    raw_axis = np.asarray(dataset.spectral_axis, dtype=float)
    axes = getattr(dataset, "calibrated_axes", None)

    if axes is None:
        return raw_axis, spectra.mean(axis=(0, 1))

    total = np.zeros_like(raw_axis)

    for row in range(spectra.shape[0]):
        for column in range(spectra.shape[1]):
            order = np.argsort(axes[row, column])
            total += np.interp(
                raw_axis, axes[row, column][order], spectra[row, column][order]
            )

    return raw_axis, total / (spectra.shape[0] * spectra.shape[1])


def find_target_peak(dataset, roi) -> float:
    """Return the position of the most prominent peak of the mean spectrum in the ROI."""
    low, high = _normalized_roi(roi)
    axis, spectrum = _representative_spectrum(dataset)
    inside = (axis >= low) & (axis <= high)

    if int(inside.sum()) < 3:
        raise ValueError("The ROI must contain at least three spectral points.")

    x_values, y_values = axis[inside], spectrum[inside]
    y_range = max(float(np.max(y_values) - np.min(y_values)), np.finfo(float).eps)

    peaks = detect_roi_peaks(
        x_values,
        y_values,
        minimum_prominence=0.01 * y_range,
        minimum_distance_points=1,
        minimum_width_points=1,
    )

    if not peaks:
        raise ValueError("No prominent peak was found in the ROI.")

    strongest = max(
        peaks,
        key=lambda peak: peak.prominence if peak.prominence is not None else -np.inf,
    )

    return float(strongest.x_position)


def fit_map(
    dataset,
    roi,
    *,
    calibrated=None,
    peak_positions=None,
    model_name: str = "Lorentzian",
    baseline_type: str = "Constant",
    peak_direction: str = DEFAULT_PEAK_DIRECTION,
    settings: dict | None = None,
    progress_callback=None,
) -> ApplicationDataset:
    """Fit target peaks in every pixel and return the result container.

    roi is the (low, high) spectral range used for the peak-evidence test
    and the fits. Without peak_positions the most prominent peak in the ROI
    is the target. With a calibrated dataset every pixel is fitted on its
    own calibrated axis, and pixels whose calibration failed are skipped.
    """
    low, high = _normalized_roi(roi)
    fit_data = calibrated if calibrated is not None else dataset

    positions = (
        [float(position) for position in peak_positions]
        if peak_positions
        else [find_target_peak(fit_data, (low, high))]
    )

    fit_settings = {
        **DEFAULT_FIT_SETTINGS,
        "baseline_type": baseline_type,
        "peak_direction": peak_direction,
        "require_valid_calibration": calibrated is not None,
        "roi_minimum": low,
        "roi_maximum": high,
        "target_peak_position": positions[0],
    }
    fit_settings.update(settings or {})

    with contextlib.redirect_stdout(io.StringIO()):
        result_maps = fit_dataset_for_peaks(
            fit_data,
            model_name,
            positions,
            fit_settings,
            progress_callback=progress_callback,
        )

    primary = result_maps[0]

    if not np.any(np.asarray(primary.fit_status, dtype=object) == "valid"):
        raise FitError("No pixel produced a valid fit.")

    return ApplicationDataset(
        spectral_dataset=dataset,
        fit_result_map=primary,
        fit_model_name=model_name,
        fit_settings=fit_settings,
        source_files=dataset.source_files,
        is_calibrated=calibrated is not None,
        calibrated_dataset=calibrated,
        peak_result_maps=result_maps,
        peak_labels=[f"Peak {index + 1}" for index in range(len(result_maps))],
    )


def analyze_map(
    dataset,
    roi,
    *,
    known_reference_position: float | None = None,
    reference_range=None,
    peak_positions=None,
    model_name: str = "Lorentzian",
    baseline_type: str = "Constant",
    peak_direction: str = DEFAULT_PEAK_DIRECTION,
    settings: dict | None = None,
    progress_callback=None,
):
    """Calibrate (when a reference position is given) and fit a map.

    Returns (application dataset, calibration map or None).
    """
    calibration_map = None
    calibrated = None

    if known_reference_position is not None:
        if reference_range is None:
            raise ValueError("A reference range is required for calibration.")

        calibration_map, calibrated = calibrate_map(
            dataset, known_reference_position, reference_range
        )

    application = fit_map(
        dataset,
        roi,
        calibrated=calibrated,
        peak_positions=peak_positions,
        model_name=model_name,
        baseline_type=baseline_type,
        peak_direction=peak_direction,
        settings=settings,
        progress_callback=progress_callback,
    )

    return application, calibration_map


def _statistics(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]

    if finite.size == 0:
        return None

    return {
        "count": int(finite.size),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


def _peak_section(label: str, fit_map, q_limit: float) -> dict:
    status = np.asarray(fit_map.fit_status, dtype=object)
    names, counts = np.unique(status.astype(str), return_counts=True)
    valid = status == "valid"

    section = {
        "label": label,
        "status_counts": {str(name): int(count) for name, count in zip(names, counts)},
        "valid_pixels": int(np.count_nonzero(valid)),
        "statistics": {
            name: _statistics(np.asarray(getattr(fit_map, name), dtype=float)[valid])
            for name in SUMMARY_PROPERTIES
        },
        "fit_window": {
            "minimum": _statistics(np.asarray(fit_map.fit_minimum, dtype=float)[valid]),
            "maximum": _statistics(np.asarray(fit_map.fit_maximum, dtype=float)[valid]),
        },
        "detection": None,
    }

    p_values = getattr(fit_map, "detection_p_value", None)

    if p_values is not None:
        q_values = benjamini_hochberg(p_values)
        section["detection"] = {
            "q_limit": q_limit,
            "pixels_at_or_below_q_limit": int(np.count_nonzero(q_values <= q_limit)),
        }

    return section


def build_map_summary(application_dataset, calibration_map=None) -> dict:
    """Collect what is needed to report and reproduce a 2D analysis."""
    dataset = application_dataset.spectral_dataset
    metadata = dataset.metadata
    maps = application_dataset.peak_result_maps or [application_dataset.fit_result_map]
    labels = application_dataset.peak_labels or [
        f"Peak {index + 1}" for index in range(len(maps))
    ]

    calibration = None

    if calibration_map is not None:
        status = np.asarray(calibration_map.status, dtype=object)
        valid = status == "valid"
        calibration = {
            "method": calibration_map.method,
            "pixels": int(status.size),
            "valid": int(np.count_nonzero(valid)),
            "offset": _statistics(np.asarray(calibration_map.offset, dtype=float)[valid]),
        }

    summary = {
        "application": {"name": "SpectraMap", "version": __version__},
        "exported": datetime.now().isoformat(timespec="seconds"),
        "dataset": {
            "size_x": metadata.size_x,
            "size_y": metadata.size_y,
            "points": metadata.size_graph,
            "scan_unit": metadata.scan_unit,
            "x_axis_unit": metadata.x_axis_unit,
            "data_unit": metadata.data_unit,
            "source_files": {
                key: str(value)
                for key, value in dict(dataset.source_files or {}).items()
            },
        },
        "calibration": calibration,
        "fit": {
            "model": application_dataset.fit_model_name,
            "calibrated": bool(application_dataset.is_calibrated),
            "settings": dict(application_dataset.fit_settings),
            "peaks": [
                _peak_section(label, fit_map, SUMMARY_Q_LIMIT)
                for label, fit_map in zip(labels, maps)
            ],
        },
    }

    return _json_safe(summary)


def export_map_results(
    application_dataset,
    output_directory,
    stem: str | None = None,
    calibration_map=None,
    *,
    figure_format: str | None = None,
    quantities=None,
    dpi: int = DEFAULT_DPI,
) -> dict[str, Path]:
    """Write the fitted-parameter CSV, the multi-peak CSV, the JSON summary and figures.

    Returns the written paths keyed "fit_map", "multi_peak" (only for more
    than one target peak), "summary" and, with a figure_format such as
    "png", "pdf" or "svg", one "figure_<quantity>" entry per heat map
    (numbered "figure_peak2_<quantity>" when there are several target
    peaks). quantities defaults to DEFAULT_FIGURE_QUANTITIES.
    """
    chosen = tuple(quantities) if quantities else DEFAULT_FIGURE_QUANTITIES
    unknown = [quantity for quantity in chosen if quantity not in QUANTITY_LABELS]

    if figure_format and unknown:
        raise ValueError(f"Unknown quantity: {', '.join(unknown)}")

    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)

    sources = dict(application_dataset.spectral_dataset.source_files or {})
    default_name = Path(sources["header"]).stem if "header" in sources else "map"
    name = _safe_stem(stem if stem else default_name)

    paths = {
        "fit_map": export_complete_csv(
            directory / f"{name}_fit_map.csv", application_dataset
        )
    }

    if len(application_dataset.peak_result_maps) > 1:
        paths["multi_peak"] = export_multi_peak_csv(
            directory / f"{name}_peaks.csv", application_dataset
        )

    summary_path = directory / f"{name}_summary.json"
    summary_path.write_text(
        json.dumps(build_map_summary(application_dataset, calibration_map), indent=2) + "\n",
        encoding="utf-8",
    )
    paths["summary"] = summary_path

    if figure_format:
        peak_count = len(application_dataset.peak_result_maps)

        for index in range(peak_count):
            for quantity in chosen:
                tag = f"peak{index + 1}_{quantity}" if peak_count > 1 else quantity
                figure = make_heatmap_figure(
                    application_dataset, quantity, peak_index=index
                )
                paths[f"figure_{tag}"] = save_figure(
                    figure, directory / f"{name}_{tag}.{figure_format}", dpi
                )

    return paths
