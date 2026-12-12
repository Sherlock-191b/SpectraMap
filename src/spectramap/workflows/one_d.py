# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""A complete 1D analysis without the graphical interface.

Load a file, optionally select a region, correct the baseline, fit a fixed
or automatically selected number of peaks, and export the results. Every
step returns a new analysis state and leaves its input unchanged, as the
interactive workbench does.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np

from ..analysis.one_d_auto_selection import run_auto_selection
from ..analysis.one_d_baseline import calculate_baseline
from ..analysis.one_d_fit_expansion import expand_fit_result
from ..analysis.one_d_fit_review import review_fit
from ..analysis.one_d_peak_fitting import fit_multiple_peaks
from ..core.constants import (
    DEFAULT_DPI,
    DEFAULT_PEAK_DIRECTION,
    FIT_INPUT_BASELINE_CORRECTED,
    FIT_INPUT_RAW,
)
from ..core.errors import FitError
from ..core.one_d_models import OneDAnalysisState
from ..data.one_d_loader import create_one_d_dataset
from ..export.figure_saver import save_figure
from ..export.one_d_csv_exporter import export_one_d_csv
from ..export.one_d_fit_exporter import (
    export_fit_summary_json,
    export_peak_table_csv,
)
from .plots import build_fit_figure

BASELINE_SCOPE_FULL = "Full Dataset"
BASELINE_SCOPE_ROI = "Selected ROI"

FIT_SOURCE_RAW = "Raw ROI data"
FIT_SOURCE_CORRECTED = "Baseline-corrected ROI data"

AUTOMATIC_PEAK_COUNT = "auto"

MINIMUM_FIT_POINTS = 8
MINIMUM_BASELINE_ROI_POINTS = 3


def _require_dataset(state: OneDAnalysisState | None):
    if state is None or state.dataset is None:
        raise ValueError("The analysis state has no dataset.")

    return state.dataset


def load_dataset(path, x_column=0, y_column=1, **options):
    """Load two columns of a text or Excel table as a sorted 1D dataset."""
    return create_one_d_dataset(path, x_column, y_column, **options)


def new_state(dataset, roi=None) -> OneDAnalysisState:
    """Start an analysis; roi is (first, second) in X units, or None."""
    state = OneDAnalysisState(dataset=dataset)

    state.add_processing_step(
        "Imported dataset",
        {
            "source": (
                None if dataset.source_path is None else str(dataset.source_path)
            ),
            "points": dataset.point_count,
        },
    )

    if roi is not None:
        state.roi.set_bounds(roi[0], roi[1], limits=dataset.x_range)
        state.add_processing_step(
            "Selected ROI", {"start": state.roi.start, "end": state.roi.end}
        )

    return state


def apply_baseline(
    state: OneDAnalysisState,
    method: str,
    parameters: dict | None = None,
    scope: str = BASELINE_SCOPE_FULL,
) -> OneDAnalysisState:
    """Return a new state with a baseline over the full data or the ROI.

    Outside the ROI the baseline is zero and the corrected data equal the
    raw data, as in the interactive workbench.
    """
    dataset = _require_dataset(state)
    x_values = dataset.x_values
    y_values = dataset.y_values

    if scope == BASELINE_SCOPE_ROI:
        if state.roi.normalized_bounds() is None:
            raise ValueError("Select an ROI before choosing 'Selected ROI'.")

        mask = state.roi.mask(x_values)

        if int(mask.sum()) < MINIMUM_BASELINE_ROI_POINTS:
            raise ValueError(
                "The selected ROI must contain at least three data points."
            )

    elif scope == BASELINE_SCOPE_FULL:
        mask = np.ones(x_values.shape, dtype=bool)

    else:
        raise ValueError(f"Unknown baseline scope: {scope}")

    result = calculate_baseline(
        x_values[mask], y_values[mask], method, dict(parameters or {})
    )

    full_baseline = np.zeros_like(y_values, dtype=float)
    full_corrected = y_values.copy()
    full_baseline[mask] = result.baseline_values
    full_corrected[mask] = result.corrected_values

    result.baseline_values = full_baseline
    result.corrected_values = full_corrected
    result.parameters = {**dict(result.parameters), "scope": scope}

    updated = deepcopy(state)
    updated.baseline_result = result
    updated.add_processing_step(
        "Applied baseline correction",
        {"method": result.method, **dict(result.parameters)},
    )

    return updated


def fit_peaks(
    state: OneDAnalysisState,
    model_name: str,
    baseline_mode: str = "Constant",
    peak_count=1,
    peak_direction: str = DEFAULT_PEAK_DIRECTION,
    fit_data_source: str = FIT_SOURCE_RAW,
    seed_parameters: list[dict] | None = None,
) -> OneDAnalysisState:
    """Return a new state with a peak fit of the ROI, or of all the data.

    peak_count is an integer or "auto" for the automatic selection. The fit
    curves in the new state cover the whole dataset and are NaN outside
    the fitted region.
    """
    dataset = _require_dataset(state)
    x_values = dataset.x_values
    y_values = dataset.y_values

    if fit_data_source == FIT_SOURCE_CORRECTED:
        baseline = state.baseline_result
        corrected = None if baseline is None else baseline.corrected_values

        if corrected is None:
            raise ValueError(
                "No applied baseline correction is available. "
                "Choose 'Raw ROI data' or apply a baseline correction first."
            )

        if corrected.size != y_values.size:
            raise ValueError(
                "The stored baseline-corrected data does not match "
                "the dataset length."
            )

        y_values = corrected
        input_kind = FIT_INPUT_BASELINE_CORRECTED

    elif fit_data_source == FIT_SOURCE_RAW:
        input_kind = FIT_INPUT_RAW

    else:
        raise ValueError(f"Unknown fit data source: {fit_data_source}")

    bounds = state.roi.normalized_bounds()
    mask = state.roi.mask(x_values)

    if int(mask.sum()) < MINIMUM_FIT_POINTS:
        raise ValueError(
            "The selected fitting range must contain at least "
            "eight data points."
        )

    scope = (
        "Full Dataset"
        if bounds is None
        else f"ROI: {bounds[0]:.6g} to {bounds[1]:.6g}"
    )

    x_fit = x_values[mask]
    y_fit = y_values[mask]

    step = {
        "scope": scope,
        "model_name": model_name,
        "fit_data_source": fit_data_source,
        "baseline_mode": baseline_mode,
        "peak_direction": peak_direction,
        "seeds": seed_parameters,
    }

    if str(peak_count).strip().lower() == AUTOMATIC_PEAK_COUNT:
        outcome = run_auto_selection(
            x_fit, y_fit, model_name, baseline_mode, peak_direction
        )
        roi_fit = outcome["result"]
        step["mode"] = "Automatic peak-count selection"
        step["recommended_peak_count"] = outcome["recommended_peak_count"]
        step["selection_note"] = outcome["selection_note"]

    else:
        roi_fit = fit_multiple_peaks(
            x_fit,
            y_fit,
            model_name=model_name,
            baseline_mode=baseline_mode,
            peak_count=int(peak_count),
            peak_direction=peak_direction,
            seed_parameters=seed_parameters,
        )

        if roi_fit.fit_status != "success":
            raise FitError(roi_fit.error_message or "Fit did not converge.")

        step["mode"] = "Manual peak count"

    step["peak_count"] = len(roi_fit.peak_results)
    step["r_squared"] = roi_fit.r_squared
    step["aic"] = roi_fit.aic
    step["bic"] = roi_fit.bic

    full_fit = expand_fit_result(roi_fit, mask)
    full_fit.input_kind = input_kind
    full_fit.baseline_mode = baseline_mode
    full_fit.peak_direction = peak_direction
    full_fit.roi_bounds = bounds
    full_fit.fit_settings = dict(step)

    updated = deepcopy(state)
    updated.fit_result = full_fit
    updated.add_processing_step("Completed peak fit", step)

    return updated


def _safe_stem(name) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in str(name).strip()
    ).strip("_")

    return cleaned or "spectrum"


def export_results(
    state: OneDAnalysisState,
    output_directory,
    stem: str | None = None,
    figure_format: str | None = None,
    dpi: int = DEFAULT_DPI,
) -> dict[str, Path]:
    """Write the curves, the peak table, the JSON summary and a figure.

    Returns the written paths keyed "curves", "peaks" (only when a fit
    exists), "summary" and "figure" (only when figure_format, such as
    "png", "pdf" or "svg", is given). The folder is created when missing.
    """
    dataset = _require_dataset(state)
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = _safe_stem(stem if stem else dataset.dataset_name)

    paths = {
        "curves": export_one_d_csv(directory / f"{name}_curves.csv", dataset, state)
    }

    if state.fit_result is not None:
        paths["peaks"] = export_peak_table_csv(
            directory / f"{name}_peaks.csv", state
        )

    paths["summary"] = export_fit_summary_json(
        directory / f"{name}_summary.json", state
    )

    if figure_format:
        paths["figure"] = save_figure(
            build_fit_figure(state),
            directory / f"{name}_fit.{figure_format.lstrip('.').lower()}",
            dpi,
        )

    return paths


def calibrate_axis(dataset, reference_position: float, reference_range):
    """Shift the X axis so that a reference line sits at its known position.

    The line is fitted with a Lorentzian and a linear baseline inside
    reference_range, given in the raw axis. Returns the shifted dataset and a
    description of the calibration; the input dataset is left unchanged.
    """
    state = fit_peaks(
        new_state(dataset, reference_range),
        "Lorentzian",
        "Linear",
        1,
        DEFAULT_PEAK_DIRECTION,
        FIT_SOURCE_RAW,
        None,
    )
    fit = state.fit_result
    problems = review_fit(fit)

    if fit.fit_status != "success" or not fit.peak_results or problems:
        detail = "; ".join(problem.rstrip(".") for problem in problems)

        raise FitError(
            "The reference line could not be fitted reliably in the given range"
            + (f": {detail}" if detail else "")
            + "."
        )

    peak = fit.peak_results[0]
    shift = float(reference_position) - float(peak.center)
    calibration = {
        "reference_position": float(reference_position),
        "reference_range": [float(reference_range[0]), float(reference_range[1])],
        "fitted_position": float(peak.center),
        "fitted_position_error": None if peak.center_error is None else float(peak.center_error),
        "shift": shift,
    }
    shifted = deepcopy(dataset)
    shifted.x_values = dataset.x_values + shift
    shifted.metadata["axis_calibration"] = calibration

    return shifted, calibration


def analyze_file(
    path,
    *,
    x_column=0,
    y_column=1,
    roi=None,
    baseline_method: str = "None",
    baseline_parameters: dict | None = None,
    baseline_scope: str = BASELINE_SCOPE_FULL,
    model_name: str = "Lorentzian",
    fit_baseline: str = "Constant",
    peak_count=1,
    peak_direction: str = DEFAULT_PEAK_DIRECTION,
    fit_data_source: str | None = None,
    seed_parameters: list[dict] | None = None,
    reference_position: float | None = None,
    reference_range=None,
) -> OneDAnalysisState:
    """Run the whole 1D analysis on one file.

    With a baseline method the fit uses the baseline-corrected data unless
    fit_data_source says otherwise. peak_count=None skips the fit.

    With a reference position and range, the X axis is first shifted so that
    the reference line sits at its known position; roi is then given in the
    shifted axis. Warnings about unreliable results are added to the fit.
    """
    if (reference_position is None) != (reference_range is None):
        raise ValueError("The reference position and range must be given together.")

    dataset = load_dataset(path, x_column, y_column)
    calibration = None

    if reference_position is not None:
        dataset, calibration = calibrate_axis(dataset, reference_position, reference_range)

    state = new_state(dataset, roi)
    corrected = str(baseline_method).strip() != "None"

    if corrected:
        state = apply_baseline(
            state, baseline_method, baseline_parameters, baseline_scope
        )

    if peak_count is None:
        return state

    source = fit_data_source or (
        FIT_SOURCE_CORRECTED if corrected else FIT_SOURCE_RAW
    )

    state = fit_peaks(
        state,
        model_name,
        fit_baseline,
        peak_count,
        peak_direction,
        source,
        seed_parameters,
    )
    fit = state.fit_result

    if fit is not None:
        for message in review_fit(fit):
            if message not in fit.warnings:
                fit.warnings.append(message)

        if calibration is not None:
            fit.fit_settings["axis_calibration"] = calibration

    return state
