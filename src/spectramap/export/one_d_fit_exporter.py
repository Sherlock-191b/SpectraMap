# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Write 1D fit results as a peak table (CSV) and a full summary (JSON)."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import __version__
from ..core.one_d_models import OneDAnalysisState, OneDPeakFitResult

PEAK_TABLE_COLUMNS = (
    "peak",
    "center",
    "center_error",
    "height",
    "height_error",
    "fwhm",
    "fwhm_error",
    "area",
    "area_error",
    "mixing",
    "mixing_error",
    "polarity",
)

STATISTIC_NAMES = (
    "r_squared",
    "adjusted_r_squared",
    "rss",
    "normalized_rss",
    "rmse",
    "reduced_chi_squared",
    "aic",
    "aicc",
    "bic",
    "durbin_watson",
    "noise_estimate",
    "parameter_count",
    "degrees_of_freedom",
)


def _require_fit(state: OneDAnalysisState | None) -> OneDPeakFitResult:
    if state is None or state.fit_result is None:
        raise ValueError("There is no fit result to export.")

    return state.fit_result


def _output_path(output_path, suffix: str) -> Path:
    """Return the path with the required suffix; create its folder."""
    path = Path(output_path)

    if path.suffix.lower() != suffix:
        path = path.with_suffix(suffix)

    path.parent.mkdir(parents=True, exist_ok=True)

    return path


def peak_table_rows(fit_result: OneDPeakFitResult) -> list[dict]:
    """Return one dictionary per fitted peak, keyed by PEAK_TABLE_COLUMNS."""
    return [
        {
            "peak": peak.peak_number,
            "center": peak.center,
            "center_error": peak.center_error,
            "height": peak.height,
            "height_error": peak.height_error,
            "fwhm": peak.fwhm,
            "fwhm_error": peak.fwhm_error,
            "area": peak.area,
            "area_error": peak.area_error,
            "mixing": peak.mixing,
            "mixing_error": peak.mixing_error,
            "polarity": peak.polarity,
        }
        for peak in fit_result.peak_results
    ]


def export_peak_table_csv(output_path, state: OneDAnalysisState) -> Path:
    """Write '# key: value' header lines and one CSV row per fitted peak."""
    fit = _require_fit(state)
    path = _output_path(output_path, ".csv")

    entries = [
        ("Application", f"SpectraMap {__version__}"),
        ("Exported", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    ]

    if state.dataset is not None:
        entries.append(("Dataset", state.dataset.dataset_name))

    bounds = state.roi.normalized_bounds()

    if bounds is not None:
        entries.append(("ROI", f"{bounds[0]:.8g} to {bounds[1]:.8g}"))

    entries += [
        ("Model", fit.model_name),
        ("Fit baseline", fit.baseline_mode),
        ("Peak direction", fit.peak_direction),
        ("Fit status", fit.fit_status),
        ("R squared", fit.r_squared),
        ("BIC", fit.bic),
    ]

    with path.open("w", newline="", encoding="utf-8") as handle:
        for key, value in entries:
            handle.write(f"# {key}: {str(value).replace(chr(10), ' ')}\n")

        writer = csv.DictWriter(
            handle, fieldnames=PEAK_TABLE_COLUMNS, lineterminator="\n"
        )
        writer.writeheader()

        for row in peak_table_rows(fit):
            writer.writerow(
                {key: ("" if value is None else value) for key, value in row.items()}
            )

    return path


def _json_safe(value):
    """Convert NumPy values, tuples and NaN into plain JSON content."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, (float, np.floating)):
        number = float(value)

        return number if np.isfinite(number) else None

    if value is None or isinstance(value, str):
        return value

    return str(value)


def _fit_section(fit: OneDPeakFitResult) -> dict:
    return {
        "model": fit.model_name,
        "status": fit.fit_status,
        "selection_status": fit.selection_status,
        "peak_count": len(fit.peak_results),
        "baseline_mode": fit.baseline_mode,
        "peak_direction": fit.peak_direction,
        "input_kind": fit.input_kind,
        "roi_bounds": fit.roi_bounds,
        "settings": dict(fit.fit_settings),
        "statistics": {name: getattr(fit, name) for name in STATISTIC_NAMES},
        "warnings": list(fit.warnings),
        "peaks": peak_table_rows(fit),
    }


def build_fit_summary(state: OneDAnalysisState) -> dict:
    """Collect everything needed to reproduce and report a 1D analysis."""
    dataset = state.dataset
    baseline = state.baseline_result
    fit = state.fit_result
    bounds = state.roi.normalized_bounds()

    summary = {
        "application": {"name": "SpectraMap", "version": __version__},
        "exported": datetime.now().isoformat(timespec="seconds"),
        "dataset": (
            None
            if dataset is None
            else {
                "name": dataset.dataset_name,
                "source": (
                    None if dataset.source_path is None else str(dataset.source_path)
                ),
                "points": dataset.point_count,
                "x_label": dataset.x_label,
                "y_label": dataset.y_label,
                "x_unit": dataset.x_unit,
                "y_unit": dataset.y_unit,
                "x_range": list(dataset.x_range),
            }
        ),
        "roi": None if bounds is None else list(bounds),
        "baseline": (
            None
            if baseline is None
            else {"method": baseline.method, "parameters": dict(baseline.parameters)}
        ),
        "fit": None if fit is None else _fit_section(fit),
        "processing_steps": list(state.processing_steps),
    }

    return _json_safe(summary)


def export_fit_summary_json(output_path, state: OneDAnalysisState) -> Path:
    """Write the full analysis summary as indented JSON."""
    path = _output_path(output_path, ".json")

    path.write_text(
        json.dumps(build_fit_summary(state), indent=2) + "\n",
        encoding="utf-8",
    )

    return path
