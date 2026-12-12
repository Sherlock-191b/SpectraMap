# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Batch recovery of flagged (bad-fit) pixels for standard and deconvolution maps.

Strategy: re-fit only flagged pixels, seeding each one from its nearest
valid neighbours (the same idea as the manual "Refit with seeds" in
Window 3), optionally with a wider fitting window. A pixel is replaced only
when the new fit passes the normal acceptance rules; everything else keeps
its previous result. Every batch can be undone.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


# Statuses worth reviewing. "valid" and "calibration_unavailable" are excluded.
REVIEW_STATUSES = (
    "low_r_squared",
    "fit_failed",
    "failed",
    "invalid_parameters",
    "low_signal",
    "no_peak",
    "skipped",
)

# Statuses selected by default in the batch dialog. "no_peak" and "skipped"
# usually mean the pixel really has no peak, so they are opt-in.
DEFAULT_REFIT_STATUSES = (
    "low_r_squared",
    "fit_failed",
    "failed",
    "invalid_parameters",
    "low_signal",
)

STATUS_DESCRIPTIONS = {
    "low_r_squared": "Fit converged but R\u00b2 is below the minimum",
    "fit_failed": "Fit window too small or fit did not converge",
    "failed": "Deconvolution fit did not converge",
    "invalid_parameters": "Fit gave non-physical parameters",
    "low_signal": "Peak amplitude below the minimum",
    "no_peak": "No statistically significant peak (or component) in this pixel",
    "skipped": "Excluded before fitting (for example, calibration not accepted)",
}

STRATEGIES = {
    "neighbor": "Neighbour-seeded refit (recommended)",
    "relaxed": "Wider fitting window",
    "both": "Neighbour-seeded, then wider window",
}

_PIXEL_FIELDS = (
    "peak_position",
    "peak_amplitude",
    "peak_intensity",
    "fwhm",
    "peak_area",
    "fit_residual",
    "r_squared",
    "baseline",
    "baseline_slope",
    "baseline_curvature",
    "detected_peak_position",
    "initial_fwhm",
    "fit_minimum",
    "fit_maximum",
    "peak_position_error",
    "peak_amplitude_error",
    "fwhm_error",
    "peak_area_error",
    "mixing",
    "mixing_error",
    "peak_polarity",
    "fit_status",
    "error_message",
    "fit_source",
    "detection_p_value",
)


@dataclass
class BatchRefitSummary:
    attempted: int
    recovered: int
    cancelled: bool
    snapshot: list
    result_maps: list


def count_statuses(fit_map) -> dict:
    """Return {status: pixel count} for one result map."""
    statuses = np.asarray(fit_map.fit_status).astype(str)
    values, counts = np.unique(statuses, return_counts=True)
    return dict(zip(values.tolist(), counts.tolist()))


def find_flagged_pixels(fit_map, statuses, masked_pixels=None):
    """Return [(row, column), ...] in row-major order for the given statuses."""
    status_array = np.asarray(fit_map.fit_status).astype(str)
    selected = np.isin(status_array, list(statuses))

    if masked_pixels is not None:
        masked = np.asarray(masked_pixels, dtype=bool)

        if masked.shape == selected.shape:
            selected &= ~masked

    rows, columns = np.nonzero(selected)
    return list(zip(rows.tolist(), columns.tolist()))


def neighbor_seed(fit_map, row, column, radius=3):
    """Median (center, fwhm) of the nearest valid neighbours, or None."""
    status = np.asarray(fit_map.fit_status).astype(str)
    size_y, size_x = status.shape

    for distance in range(1, radius + 1):
        row_low = max(0, row - distance)
        row_high = min(size_y, row + distance + 1)
        column_low = max(0, column - distance)
        column_high = min(size_x, column + distance + 1)

        valid = status[row_low:row_high, column_low:column_high] == "valid"

        if not np.any(valid):
            continue

        centers = np.asarray(
            fit_map.peak_position[row_low:row_high, column_low:column_high],
            dtype=float,
        )[valid]
        widths = np.asarray(
            fit_map.fwhm[row_low:row_high, column_low:column_high],
            dtype=float,
        )[valid]

        finite = np.isfinite(centers) & np.isfinite(widths) & (widths > 0)

        if np.any(finite):
            return (
                float(np.median(centers[finite])),
                float(np.median(widths[finite])),
            )

    return None


def global_seed(fit_map):
    """Median (center, fwhm) over all valid pixels, or None."""
    status = np.asarray(fit_map.fit_status).astype(str)
    valid = status == "valid"

    if not np.any(valid):
        return None

    centers = np.asarray(fit_map.peak_position, dtype=float)[valid]
    widths = np.asarray(fit_map.fwhm, dtype=float)[valid]
    finite = np.isfinite(centers) & np.isfinite(widths) & (widths > 0)

    if not np.any(finite):
        return None

    return (
        float(np.median(centers[finite])),
        float(np.median(widths[finite])),
    )


def snapshot_pixels(result_maps, pixels):
    """Copy every stored value for the given pixels so a batch can be undone."""
    snapshot = []

    for result_map in result_maps:
        entries = {}

        for row, column in pixels:
            values = {}

            for name in _PIXEL_FIELDS:
                array = getattr(result_map, name, None)
                values[name] = None if array is None else array[row, column]

            curves = getattr(result_map, "fitted_curves", None)
            values["fitted_curve"] = (
                None
                if curves is None
                else np.array(curves[row, column, :], copy=True)
            )

            total = getattr(result_map, "total_fitted_curves", None)
            values["total_curve"] = (
                None
                if total is None
                else np.array(total[row, column, :], copy=True)
            )

            entries[(row, column)] = values

        snapshot.append(entries)

    return snapshot


def restore_snapshot(result_maps, snapshot):
    """Put back the values saved by snapshot_pixels()."""
    for result_map, entries in zip(result_maps, snapshot):
        for (row, column), values in entries.items():
            for name, value in values.items():
                if name == "fitted_curve":
                    target = getattr(result_map, "fitted_curves", None)

                    if target is not None and value is not None:
                        target[row, column, :] = value

                elif name == "total_curve":
                    target = getattr(
                        result_map, "total_fitted_curves", None
                    )

                    if target is not None and value is not None:
                        target[row, column, :] = value

                else:
                    target = getattr(result_map, name, None)

                    if target is not None:
                        target[row, column] = value


def _pixel_axis_and_spectrum(application_dataset, row, column):
    dataset = application_dataset.spectral_dataset
    spectrum = np.asarray(dataset.spectra[row, column, :], dtype=float)

    if (
        application_dataset.is_calibrated
        and application_dataset.calibrated_dataset is not None
    ):
        axis = np.asarray(
            application_dataset.calibrated_dataset.calibrated_axes[
                row, column, :
            ],
            dtype=float,
        )
    else:
        axis = np.asarray(dataset.spectral_axis, dtype=float).reshape(-1)

    return axis, spectrum


def _refit_standard_pixel(application_dataset, primary, row, column, strategy):
    from .fit_worker import _fit_one_pixel, store_single_result

    if (
        application_dataset.is_calibrated
        and application_dataset.calibrated_dataset is not None
    ):
        dataset = application_dataset.calibrated_dataset
    else:
        dataset = application_dataset.spectral_dataset

    base = dict(application_dataset.fit_settings or {})
    target = base.get("target_peak_position")
    seed = neighbor_seed(primary, row, column) or global_seed(primary)

    attempts = []

    if strategy in ("neighbor", "both"):
        settings = dict(base)
        settings.update(
            {
                "user_seeded_refit": True,
                "fast_mode": False,
                "maximum_fev": 30000,
                "return_fitted_curve": True,
                "fixed_parameters": {},
            }
        )

        if seed is not None:
            settings["initial_peak_position"] = seed[0]
            settings["initial_fwhm"] = seed[1]

        if target is not None:
            settings["target_peak_position"] = float(target)

        attempts.append(settings)

    if strategy in ("relaxed", "both"):
        settings = dict(base)
        settings.update(
            {
                "fast_mode": False,
                "maximum_fev": 30000,
                "return_fitted_curve": True,
                "skip_automatic_peak_detection": True,
                "local_window_multiplier": max(
                    5.0, float(base.get("local_window_multiplier", 3.0))
                ),
                "minimum_local_fit_points": min(
                    int(base.get("minimum_local_fit_points", 9)), 6
                ),
            }
        )

        if target is not None:
            settings["target_peak_position"] = float(target)
            settings["initial_peak_position"] = float(target)

        attempts.append(settings)

    for settings in attempts:
        try:
            result = _fit_one_pixel(
                dataset,
                row,
                column,
                application_dataset.fit_model_name,
                settings,
            )
        except Exception:
            continue

        if result.fit_status == "valid":
            result.fit_source = "batch_refit"
            store_single_result(result, row, column, primary)
            return True

    return False


def _refit_deconvolution_pixel(
    application_dataset,
    result_maps,
    row,
    column,
    strategy,
    minimum_r_squared,
):
    from .two_d_deconvolution import (
        _scale_amplitudes_to_pixel,
        fit_single_pixel_deconvolution,
        store_deconvolution_pixel_result,
    )

    primary = result_maps[0]
    components = list(primary.components)
    roi_start = getattr(primary, "roi_minimum", None)
    roi_end = getattr(primary, "roi_maximum", None)
    baseline_mode = getattr(primary, "baseline_mode", None) or "Constant"

    axis, spectrum = _pixel_axis_and_spectrum(
        application_dataset, row, column
    )

    seeded = list(components)

    for index, result_map in enumerate(result_maps[: len(components)]):
        seed = neighbor_seed(result_map, row, column) or global_seed(
            result_map
        )

        if seed is not None:
            seeded[index] = replace(
                components[index], center=seed[0], fwhm=seed[1]
            )

    seeded = _scale_amplitudes_to_pixel(
        seeded, axis, spectrum, roi_start, roi_end
    )

    labeling = str(
        (application_dataset.fit_settings or {}).get(
            "component_labeling",
            "track",
        )
    )

    attempts = []

    if strategy in ("neighbor", "both"):
        attempts.append(
            (
                seeded,
                {
                    "maximum_fev": 30000,
                    "component_labeling": labeling,
                },
            )
        )

    if strategy in ("relaxed", "both"):
        attempts.append(
            (
                components,
                {
                    "maximum_fev": 60000,
                    "tolerance": 1e-9,
                    "component_labeling": labeling,
                },
            )
        )

    for attempt_components, fit_settings in attempts:
        try:
            fit = fit_single_pixel_deconvolution(
                application_dataset,
                attempt_components,
                row,
                column,
                roi_start=roi_start,
                roi_end=roi_end,
                baseline_mode=baseline_mode,
                fit_settings=fit_settings,
                prune_components=True,
            )
        except Exception:
            continue

        if not np.isfinite(fit.r_squared) or fit.r_squared < minimum_r_squared:
            continue

        store_deconvolution_pixel_result(
            fit, attempt_components, result_maps, row, column, axis
        )

        for result_map in result_maps:
            result_map.fit_source[row, column] = "batch_refit"

        return True

    return False


def refit_flagged_pixels(
    application_dataset,
    pixels,
    strategy="neighbor",
    progress_callback=None,
    cancel_check=None,
    minimum_r_squared=None,
):
    """Refit the given pixels in place and return a BatchRefitSummary."""
    result_maps = list(
        getattr(application_dataset, "peak_result_maps", None) or []
    )

    if not result_maps:
        result_maps = [application_dataset.fit_result_map]

    primary = result_maps[0]
    is_deconvolution = bool(getattr(primary, "components", None))

    if minimum_r_squared is None:
        minimum_r_squared = float(
            (application_dataset.fit_settings or {}).get(
                "minimum_r_squared", 0.85
            )
        )

    snapshot = snapshot_pixels(result_maps, pixels)
    attempted = 0
    recovered = 0
    cancelled = False

    for index, (row, column) in enumerate(pixels):
        if cancel_check is not None and cancel_check():
            cancelled = True
            break

        if is_deconvolution:
            ok = _refit_deconvolution_pixel(
                application_dataset,
                result_maps,
                row,
                column,
                strategy,
                minimum_r_squared,
            )
        else:
            ok = _refit_standard_pixel(
                application_dataset, primary, row, column, strategy
            )

        attempted += 1
        recovered += int(ok)

        if progress_callback is not None:
            progress_callback(index + 1, len(pixels))

    return BatchRefitSummary(
        attempted=attempted,
        recovered=recovered,
        cancelled=cancelled,
        snapshot=snapshot,
        result_maps=result_maps,
    )

WEAK_PEAK_SOURCE = "weak_peak"


def estimate_pixel_noise(axis, spectrum, minimum=None, maximum=None):
    """Robust noise level from point-to-point differences in the ROI."""
    x = np.asarray(axis, dtype=float).reshape(-1)
    y = np.asarray(spectrum, dtype=float).reshape(-1)

    keep = np.isfinite(x) & np.isfinite(y)

    if minimum is not None and maximum is not None:
        low, high = sorted((float(minimum), float(maximum)))
        keep &= (x >= low) & (x <= high)

    x = x[keep]
    y = y[keep]

    if y.size < 5:
        return float("nan")

    y = y[np.argsort(x)]
    differences = np.diff(y)
    spread = np.median(np.abs(differences - np.median(differences)))

    return float(1.4826 * spread / np.sqrt(2.0))


def _weak_peak_settings(base, center, fwhm, target):
    settings = dict(base)
    settings.update(
        {
            "user_seeded_refit": True,
            "fast_mode": False,
            "maximum_fev": 30000,
            "return_fitted_curve": True,
            "fixed_parameters": {},
            "initial_peak_position": float(center),
            "initial_fwhm": float(fwhm),
            "target_peak_position": float(
                center if target is None else target
            ),
        }
    )
    return settings


def refit_weak_peaks(
    application_dataset,
    pixels,
    minimum_height=0.0,
    minimum_snr=3.0,
    position_tolerance=1.0,
    progress_callback=None,
    cancel_check=None,
):
    """Rescue small peaks in pixels the statistical screening rejected.

    Each pixel is fitted with the target position and the typical width of
    the valid pixels. The fit is kept only when it is valid, lies within
    position_tolerance x FWHM of the target, has a plausible width, is at
    least minimum_height tall and at least minimum_snr x the pixel's own
    noise. Rescued pixels are marked fit_source = "weak_peak".
    """
    from .fit_worker import _fit_one_pixel, store_single_result

    result_maps = list(
        getattr(application_dataset, "peak_result_maps", None) or []
    )

    if not result_maps:
        result_maps = [application_dataset.fit_result_map]

    primary = result_maps[0]
    snapshot = snapshot_pixels(result_maps, pixels)

    if getattr(primary, "components", None):
        return BatchRefitSummary(0, 0, False, snapshot, result_maps)

    base = dict(application_dataset.fit_settings or {})
    target = base.get("target_peak_position")
    reference = global_seed(primary)

    if reference is None:
        return BatchRefitSummary(0, 0, False, snapshot, result_maps)

    center = float(target) if target is not None else reference[0]
    fwhm = reference[1]

    if (
        application_dataset.is_calibrated
        and application_dataset.calibrated_dataset is not None
    ):
        dataset = application_dataset.calibrated_dataset
    else:
        dataset = application_dataset.spectral_dataset

    settings = _weak_peak_settings(base, center, fwhm, target)
    attempted = 0
    recovered = 0
    cancelled = False

    for index, (row, column) in enumerate(pixels):
        if cancel_check is not None and cancel_check():
            cancelled = True
            break

        attempted += 1

        try:
            result = _fit_one_pixel(
                dataset,
                row,
                column,
                application_dataset.fit_model_name,
                settings,
            )
        except Exception:
            result = None

        if result is not None and _passes_weak_rules(
            result,
            application_dataset,
            row,
            column,
            center,
            fwhm,
            minimum_height,
            minimum_snr,
            position_tolerance,
            base,
        ):
            result.fit_status = "valid"
            result.fit_source = WEAK_PEAK_SOURCE
            store_single_result(result, row, column, primary)

            p_values = getattr(primary, "detection_p_value", None)

            if p_values is not None:
                p_values[row, column] = 0.0

            recovered += 1

        if progress_callback is not None:
            progress_callback(index + 1, len(pixels))

    return BatchRefitSummary(
        attempted=attempted,
        recovered=recovered,
        cancelled=cancelled,
        snapshot=snapshot,
        result_maps=result_maps,
    )


def _passes_weak_rules(
    result,
    application_dataset,
    row,
    column,
    center,
    fwhm,
    minimum_height,
    minimum_snr,
    position_tolerance,
    base,
):
    if result.fit_status not in ("valid", "low_signal"):
        return False

    position = result.peak_position
    width = result.fwhm
    amplitude = result.peak_amplitude

    if any(
        value is None or not np.isfinite(value)
        for value in (position, width, amplitude)
    ):
        return False

    if width <= 0.0 or not 0.25 * fwhm <= width <= 4.0 * fwhm:
        return False

    if abs(position - center) > position_tolerance * fwhm:
        return False

    height = abs(float(amplitude))

    if height < float(minimum_height):
        return False

    axis, spectrum = _pixel_axis_and_spectrum(
        application_dataset, row, column
    )

    noise = estimate_pixel_noise(
        axis,
        spectrum,
        base.get("roi_minimum"),
        base.get("roi_maximum"),
    )

    if not np.isfinite(noise) or noise <= 0.0:
        return False

    return height / noise >= float(minimum_snr)