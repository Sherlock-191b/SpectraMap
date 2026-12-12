# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Reproducible accuracy checks of the 2D analysis on synthetic maps with known truth.

Every experiment generates maps whose true parameters are known, runs the same
analysis as spectramap-cli map2d, and compares the result with the truth. The
rows it returns are plain dictionaries, written to CSV by write_results.
"""

from __future__ import annotations

import csv
import json
import math
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import curve_fit

from . import __version__

# The peak-evidence scores are part of the analysis; the experiment on
# detection performance reads them directly instead of running the fits.
from .analysis.fit_worker import _score_map_detection
from .core.constants import DEFAULT_PEAK_DIRECTION
from .core.errors import CalibrationError, FitError, SpectraMapError
from .export.one_d_fit_exporter import peak_table_rows
from .synthetic import SILICON_POSITION, make_tmd_map
from .synthetic_1d import (
    Component,
    SyntheticSpectrum,
    make_pl_spectrum,
    make_raman_spectrum,
    pseudo_voigt,
    write_spectrum_files,
)
from .workflows import two_d
from .workflows.one_d import BASELINE_SCOPE_FULL, BASELINE_SCOPE_ROI, analyze_file

TARGET_POSITION = 404.5
REGION = (390.0, 420.0)
REFERENCE_RANGE = (505.0, 535.0)

METRIC_NAMES = ("position_bias", "position_rmse", "fwhm_bias_percent", "height_bias_percent")

FULL_GRID = {
    "size": (12, 10),
    "noise_levels": (1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
    "separations": (15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 75.0, 100.0),
    "multipliers": (1.5, 2.0, 3.0),
    "drift_amplitudes": (0.5, 1.0, 2.0, 4.0),
    "silicon_heights": (3000.0, 300.0, 100.0),
    "detection_heights": (0.0, 15.0, 20.0, 25.0, 30.0, 40.0, 60.0, 120.0, 600.0),
    "detection_noise": 15.0,
    "detection_size": (14, 12),
    "repeats": 8,
    "r2_noise_levels": (30.0, 100.0, 300.0),
    "r2_limits": (0.85, 0.6, 0.4, 0.2),
    "scenarios": None,
    "noise_factors": (0.3, 1.0, 3.0, 10.0, 30.0),
    "scenario_repeats": 5,
    "pl_separations_mev": (15.0, 20.0, 30.0, 40.0, 60.0),
    "pl_widths_mev": (30.0, 45.0, 60.0, 80.0),
    "pl_repeats": 5,
    "comparison_noise": (3.0, 30.0),
    "runtime_sizes": ((8, 6), (16, 12), (32, 24), (64, 48)),
    "measured_snr": (4.0, 6.0, 10.0, 15.0, 25.0, 40.0, 80.0),
    "measured_repeats": 20,
}

QUICK_GRID = {
    "size": (8, 6),
    "noise_levels": (3.0, 100.0),
    "separations": (20.0, 50.0),
    "multipliers": (1.5, 3.0),
    "drift_amplitudes": (1.0, 4.0),
    "silicon_heights": (3000.0,),
    "detection_heights": (30.0, 600.0),
    "detection_noise": 15.0,
    "detection_size": (10, 8),
    "repeats": 1,
    "r2_noise_levels": (100.0,),
    "r2_limits": (0.85, 0.4),
    "scenarios": ("raman_mos2_on_sio2", "pl_wse2"),
    "noise_factors": (1.0, 10.0),
    "scenario_repeats": 1,
    "pl_separations_mev": (30.0, 60.0),
    "pl_widths_mev": (45.0,),
    "pl_repeats": 1,
    "comparison_noise": (3.0,),
    "runtime_sizes": ((6, 5), (8, 6)),
    "measured_snr": (10.0,),
    "measured_repeats": 1,
}


def _nan_metrics() -> dict:
    return {name: math.nan for name in METRIC_NAMES}


def score_fit(fit_map, truth) -> dict:
    """Compare a fitted map with the true A1g parameters inside the flake."""
    status = np.asarray(fit_map.fit_status, dtype=object)
    valid = status == "valid"
    flake = truth["flake"]
    selected = flake & valid

    row = {
        "flake_pixels": int(flake.sum()),
        "recovered_pixels": int(selected.sum()),
        "false_positive_pixels": int((valid & ~flake).sum()),
    }
    row["recovery_rate"] = row["recovered_pixels"] / row["flake_pixels"]

    if not selected.any():
        return {**row, **_nan_metrics()}

    error = (np.asarray(fit_map.peak_position, dtype=float) - truth["a1g_position"])[selected]
    width = np.asarray(fit_map.fwhm, dtype=float)[selected] / truth["fwhm"][selected]
    height = np.asarray(fit_map.peak_amplitude, dtype=float)[selected] / truth["a1g_height"][selected]

    return {
        **row,
        "position_bias": float(np.median(error)),
        "position_rmse": float(np.sqrt(np.mean(error**2))),
        "fwhm_bias_percent": float(100.0 * (np.median(width) - 1.0)),
        "height_bias_percent": float(100.0 * (np.median(height) - 1.0)),
    }


def _score_run(synthetic, *, calibrate: bool, settings=None):
    """Analyse one synthetic map; a failed analysis counts as nothing recovered."""
    reference = (
        {"known_reference_position": SILICON_POSITION, "reference_range": REFERENCE_RANGE}
        if calibrate
        else {}
    )

    try:
        application, calibration_map = two_d.analyze_map(
            synthetic.dataset, REGION, peak_positions=[TARGET_POSITION], settings=settings, **reference
        )
    except (CalibrationError, FitError):
        flake_pixels = int(synthetic.truth["flake"].sum())
        failed = {
            "flake_pixels": flake_pixels,
            "recovered_pixels": 0,
            "false_positive_pixels": 0,
            "recovery_rate": 0.0,
        }

        return {**failed, **_nan_metrics()}, None

    return score_fit(application.fit_result_map, synthetic.truth), calibration_map


def recovery_vs_noise(noise_levels, size, seed) -> list[dict]:
    """Accuracy of an isolated A1g-like peak, with drift removed by calibration."""
    rows = []

    for noise in noise_levels:
        synthetic = make_tmd_map(
            size[0], size[1], seed=seed, drift_amplitude=2.0, noise=noise, e2g_height=0.0
        )
        metrics, calibration_map = _score_run(synthetic, calibrate=True)
        residual = math.nan

        if calibration_map is not None:
            valid = calibration_map.status == "valid"
            residual = float(np.std((calibration_map.offset + synthetic.truth["drift"])[valid]))

        rows.append(
            {
                "noise": noise,
                "snr": synthetic.parameters["a1g_height"] / noise,
                "calibration_residual_std": residual,
                **metrics,
            }
        )

    return rows


def overlap_bias(separations, multipliers, size, seed) -> list[dict]:
    """Bias of the fitted A1g-like peak from a neighbouring line, for several windows."""
    rows = []

    for separation in separations:
        synthetic = make_tmd_map(
            size[0], size[1], seed=seed, drift_amplitude=0.0, e2g_position=TARGET_POSITION - separation
        )

        for multiplier in multipliers:
            metrics, _ = _score_run(
                synthetic, calibrate=False, settings={"local_window_multiplier": multiplier}
            )
            rows.append({"separation": separation, "window_multiplier": multiplier, **metrics})

    return rows


def calibration_accuracy(drift_amplitudes, silicon_heights, size, seed, noise: float = 3.0) -> list[dict]:
    """How well the per-pixel offsets undo the true drift."""
    rows = []

    for silicon_height in silicon_heights:
        for drift in drift_amplitudes:
            synthetic = make_tmd_map(
                size[0], size[1], seed=seed, drift_amplitude=drift, silicon_height=silicon_height, noise=noise
            )
            row = {
                "silicon_height": silicon_height,
                "drift_amplitude": drift,
                "snr": silicon_height / noise,
                "pixels": synthetic.dataset.metadata.pixel_count,
            }

            try:
                calibration_map, _ = two_d.calibrate_map(synthetic.dataset, SILICON_POSITION, REFERENCE_RANGE)
            except CalibrationError:
                rows.append(
                    {**row, "valid_pixels": 0, "residual_mean": math.nan, "residual_std": math.nan, "residual_max": math.nan}
                )
                continue

            valid = calibration_map.status == "valid"
            residual = (calibration_map.offset + synthetic.truth["drift"])[valid]
            rows.append(
                {
                    **row,
                    "valid_pixels": int(valid.sum()),
                    "residual_mean": float(np.mean(residual)),
                    "residual_std": float(np.std(residual)),
                    "residual_max": float(np.max(np.abs(residual))),
                }
            )

    return rows


def detection_performance(heights, noise, size, repeats, seed) -> list[dict]:
    """Power and false discoveries of the peak-evidence test at two q limits."""
    rows = []
    settings = {"roi_minimum": REGION[0], "roi_maximum": REGION[1], "baseline_type": "Constant"}

    for index, height in enumerate(heights):
        scores = {f"{kind}_{label}": [] for kind in ("power", "fdp", "fpr") for label in ("q10", "q01")}

        for repeat in range(repeats):
            synthetic = make_tmd_map(
                size[0], size[1], seed=seed + repeat + 1000 * index, drift_amplitude=0.0,
                a1g_height=height, e2g_height=0.0, noise=noise,
            )
            flake = synthetic.truth["flake"]
            q_values = np.asarray(_score_map_detection(synthetic.dataset, settings)["q_value"], dtype=float)

            for label, limit in (("q10", 0.10), ("q01", 0.01)):
                detected = np.isfinite(q_values) & (q_values <= limit)
                false_hits = int((detected & ~flake).sum())
                scores[f"power_{label}"].append(int((detected & flake).sum()) / int(flake.sum()))
                scores[f"fdp_{label}"].append(false_hits / int(detected.sum()) if detected.any() else 0.0)
                scores[f"fpr_{label}"].append(false_hits / int((~flake).sum()))

        rows.append(
            {
                "height": height,
                "noise": noise,
                "snr": height / noise,
                "repeats": repeats,
                **{name: float(np.mean(values)) for name, values in scores.items()},
            }
        )

    return rows


def r_squared_limit(noise_levels, limits, size, seed) -> list[dict]:
    """Recovery and accuracy of the A1g-like peak for several minimum-R-squared limits."""
    rows = []

    for noise in noise_levels:
        synthetic = make_tmd_map(
            size[0], size[1], seed=seed, drift_amplitude=2.0, noise=noise, e2g_height=0.0
        )

        for limit in limits:
            metrics, _ = _score_run(synthetic, calibrate=True, settings={"minimum_r_squared": limit})
            rows.append(
                {
                    "noise": noise,
                    "snr": synthetic.parameters["a1g_height"] / noise,
                    "minimum_r_squared": limit,
                    **metrics,
                }
            )

    return rows


BASE_NOISE = {"raman": 3.0, "pl": 8.0}

# name, technique, sample, region, number of peaks, named lines (empty: the
# whole band is the line), baseline method.
SCENARIOS = (
    ("raman_si_substrate", "raman", "si_sio2_substrate", (500.0, 540.0), 1, ("Si",), "None"),
    ("raman_hbn_on_sio2", "raman", "hbn_on_sio2", (1300.0, 1430.0), 1, ("hBN E2g",), "None"),
    ("raman_hbn_hbn_on_sio2", "raman", "hbn_hbn_on_sio2", (1300.0, 1430.0), 1, ("hBN E2g",), "None"),
    ("raman_mos2_on_sio2", "raman", "mos2_on_sio2", (365.0, 425.0), 2, ("MoS2 E2g", "MoS2 A1g"), "None"),
    ("raman_mos2_on_pdms", "raman", "mos2_on_pdms", (365.0, 425.0), 2, ("MoS2 E2g", "MoS2 A1g"), "Linear"),
    ("raman_pdms_band", "raman", "mos2_on_pdms", (465.0, 515.0), 1, ("PDMS Si-O-Si",), "None"),
    ("raman_hbn_on_mos2", "raman", "hbn_on_mos2_on_sio2", (365.0, 425.0), 2, ("MoS2 E2g", "MoS2 A1g"), "None"),
    ("raman_hbn_mos2_hbn", "raman", "hbn_mos2_hbn_on_sio2", (365.0, 425.0), 2, ("MoS2 E2g", "MoS2 A1g"), "None"),
    ("pl_mos2", "pl", "mos2_on_sio2", (1.74, 1.96), 1, (), "None"),
    ("pl_wse2", "pl", "wse2_on_sio2", (1.55, 1.75), 1, (), "None"),
    ("pl_hbn_mos2_hbn", "pl", "hbn_mos2_hbn_on_sio2", (1.74, 1.96), 1, (), "None"),
)


def _composite_line(components, region) -> dict:
    """Position, width and height of the whole band that the components form."""
    grid = np.linspace(region[0], region[1], 20001)
    total = np.zeros_like(grid)

    for component in components:
        total = total + pseudo_voigt(grid, component.position, component.fwhm, component.height, component.shape)

    peak = int(np.argmax(total))
    above = np.nonzero(total >= 0.5 * total[peak])[0]

    return {
        "line": "composite",
        "center": float(grid[peak]),
        "fwhm": float(grid[above[-1]] - grid[above[0]]),
        "height": float(total[peak]),
    }


def _scenario_truth(spectrum, region, line_names) -> list[dict]:
    if not line_names:
        return [_composite_line(spectrum.components, region)]

    lines = sorted((c for c in spectrum.components if c.name in line_names), key=lambda c: c.position)

    return [{"line": c.name, "center": c.position, "fwhm": c.fwhm, "height": c.height} for c in lines]


def _fit_centers(spectrum, region, peaks, baseline, directory) -> list[tuple[float, float, float]]:
    """Fit a synthetic spectrum through the same workflow as spectramap-cli fit1d."""
    path = write_spectrum_files(spectrum, directory)["data"]
    state = analyze_file(
        path,
        x_column=0,
        y_column=1,
        roi=region,
        baseline_method=baseline,
        baseline_parameters={},
        baseline_scope=BASELINE_SCOPE_FULL if baseline == "None" else BASELINE_SCOPE_ROI,
        model_name="Lorentzian",
        fit_baseline="Constant",
        peak_count=peaks,
        peak_direction=DEFAULT_PEAK_DIRECTION,
        fit_data_source=None,
    )
    fitted = []

    for row in sorted(peak_table_rows(state.fit_result), key=lambda row: row["center"]):
        if row["center"] is None or row["fwhm"] is None:
            raise ValueError("A fitted peak has no position or width.")

        sigma = row.get("center_error")
        fitted.append((float(row["center"]), float(row["fwhm"]), math.nan if sigma is None else float(sigma)))

    return fitted


def _scenario_row(scenario, technique, sample, noise, line, repeats, failures, errors, widths, sigmas) -> dict:
    row = {
        "scenario": scenario,
        "technique": technique,
        "sample": sample,
        "line": line["line"],
        "noise": noise,
        "snr": line["height"] / noise,
        "true_center": line["center"],
        "true_fwhm": line["fwhm"],
        "repeats": repeats,
        "failures": failures,
    }

    if not errors:
        return {
            **row,
            "center_bias": math.nan,
            "center_rmse": math.nan,
            "fwhm_bias_percent": math.nan,
            "reported_center_error": math.nan,
            "coverage_2sigma": math.nan,
        }

    error = np.asarray(errors, dtype=float)
    sigma = np.asarray(sigmas, dtype=float)
    known = np.isfinite(sigma)

    return {
        **row,
        "center_bias": float(np.mean(error)),
        "center_rmse": float(np.sqrt(np.mean(error**2))),
        "fwhm_bias_percent": float(100.0 * (np.mean(widths) - 1.0)),
        "reported_center_error": float(np.mean(sigma[known])) if known.any() else math.nan,
        "coverage_2sigma": (
            float(np.mean(np.abs(error[known]) <= 2.0 * sigma[known])) if known.any() else math.nan
        ),
    }


def scenario_recovery(scenarios, noise_factors, repeats, seed) -> list[dict]:
    """Recovery of the lines of each 1D scenario of the measured archive.

    scenarios names the SCENARIOS to run (None runs all). noise_factors
    multiply the default noise of the technique; every setting is repeated
    with independent noise.
    """
    chosen = [scenario for scenario in SCENARIOS if scenarios is None or scenario[0] in scenarios]
    rows = []

    with tempfile.TemporaryDirectory() as directory:
        for index, (name, technique, sample, region, peaks, line_names, baseline) in enumerate(chosen):
            make = make_raman_spectrum if technique == "raman" else make_pl_spectrum
            truth = _scenario_truth(make(sample, noise=0.0), region, line_names)

            for factor_index, factor in enumerate(noise_factors):
                noise = BASE_NOISE[technique] * factor
                errors = [[] for _ in truth]
                widths = [[] for _ in truth]
                sigmas = [[] for _ in truth]
                failures = 0

                for repeat in range(repeats):
                    spectrum = make(sample, seed=seed + 10000 * index + 100 * factor_index + repeat, noise=noise)

                    try:
                        fitted = _fit_centers(spectrum, region, peaks, baseline, directory)

                        if len(fitted) != len(truth):
                            raise ValueError("The number of fitted peaks is not the number of lines.")
                    except (SpectraMapError, ValueError, RuntimeError):
                        failures += 1
                        continue

                    for position, (center, width, sigma) in enumerate(fitted):
                        errors[position].append(center - truth[position]["center"])
                        widths[position].append(width / truth[position]["fwhm"])
                        sigmas[position].append(sigma)

                for position, line in enumerate(truth):
                    rows.append(
                        _scenario_row(
                            name, technique, sample, noise, line, repeats, failures,
                            errors[position], widths[position], sigmas[position],
                        )
                    )

    return rows


def pl_resolution(separations_mev, widths_mev, repeats, seed) -> list[dict]:
    """Can a two-peak fit separate an exciton from a lower-energy trion?

    The trion is 30% as high as the exciton and 10% broader. Positions are
    in meV; the errors are fitted minus true.
    """
    exciton_position = 1.865
    energy = np.linspace(1.5, 2.3, 801)
    rows = []

    with tempfile.TemporaryDirectory() as directory:
        for index, separation in enumerate(separations_mev):
            for width_index, width in enumerate(widths_mev):
                components = (
                    Component("A exciton", exciton_position, width / 1000.0, 1000.0, 0.5),
                    Component("A trion", exciton_position - separation / 1000.0, 1.1 * width / 1000.0, 300.0, 0.5),
                )
                clean = 20.0 + sum(
                    pseudo_voigt(energy, c.position, c.fwhm, c.height, c.shape) for c in components
                )
                trion_errors, exciton_errors = [], []
                failures = 0

                for repeat in range(repeats):
                    generator = np.random.default_rng(seed + 10000 * index + 100 * width_index + repeat)
                    spectrum = SyntheticSpectrum(
                        "pl_resolution", "pl", "Exciton and trion", energy,
                        clean + generator.normal(0.0, 8.0, energy.size),
                        "Energy (eV)", "PL intensity (counts)", components, {},
                    )

                    try:
                        fitted = _fit_centers(spectrum, (1.70, 1.95), 2, "None", directory)

                        if len(fitted) != 2:
                            raise ValueError("The number of fitted peaks is not two.")
                    except (SpectraMapError, ValueError, RuntimeError):
                        failures += 1
                        continue

                    trion_errors.append(1000.0 * (fitted[0][0] - components[1].position))
                    exciton_errors.append(1000.0 * (fitted[1][0] - components[0].position))

                row = {
                    "separation_mev": separation,
                    "width_mev": width,
                    "separation_over_width": separation / width,
                    "repeats": repeats,
                    "failures": failures,
                }

                for label, errors in (("exciton", exciton_errors), ("trion", trion_errors)):
                    values = np.asarray(errors, dtype=float)
                    row[f"{label}_bias_mev"] = float(np.mean(values)) if values.size else math.nan
                    row[f"{label}_rmse_mev"] = float(np.sqrt(np.mean(values**2))) if values.size else math.nan

                rows.append(row)

    return rows


# Scenarios built from the fits of six measured Raman spectra (fit1d with a
# Lorentzian and a linear baseline): fitted widths, height ratios and the real
# axis (1024 points). name, sample label, axis range, points, region, number
# of peaks, lines as (name, position, FWHM, height).
MEASURED_SCENARIOS = (
    (
        "measured_mos2_600", "mos2_600_grating", (76.5, 2607.6), 1024, (360.0, 430.0), 2,
        (("MoS2 E2g", 383.0, 7.3, 4000.0), ("MoS2 A1g", 408.4, 8.1, 5600.0)),
    ),
    (
        "measured_mos2_fine", "mos2_fine_grating", (89.4, 1374.9), 1024, (360.0, 430.0), 2,
        (("MoS2 E2g", 381.2, 3.1, 4600.0), ("MoS2 A1g", 406.6, 3.5, 6000.0)),
    ),
    (
        "measured_hbn_600", "hbn_600_grating", (308.0, 2826.7), 1024, (1300.0, 1430.0), 1,
        (("hBN E2g", 1366.0, 10.5, 1000.0),),
    ),
)


def _measured_spectrum(name, sample, axis_range, points, lines, noise, seed):
    axis = np.linspace(axis_range[0], axis_range[1], points)
    components = tuple(Component(label, center, fwhm, height) for label, center, fwhm, height in lines)
    signal = 50.0 + 0.02 * (axis - axis[0])

    for component in components:
        signal = signal + pseudo_voigt(axis, component.position, component.fwhm, component.height, component.shape)

    signal = signal + np.random.default_rng(seed).normal(0.0, noise, axis.size)

    return SyntheticSpectrum(
        name, "raman", sample, axis, signal, "Raman shift (cm-1)", "Intensity (counts)", components, {}
    )


def measured_recovery(snr_levels, repeats, seed) -> list[dict]:
    """Recovery of lines in spectra built from the measured data.

    The noise is the height of the strongest line divided by each value of
    snr_levels; every setting is repeated with independent noise.
    """
    rows = []

    with tempfile.TemporaryDirectory() as directory:
        for index, (name, sample, axis_range, points, region, peaks, lines) in enumerate(MEASURED_SCENARIOS):
            truth = [
                {"line": label, "center": center, "fwhm": fwhm, "height": height}
                for label, center, fwhm, height in sorted(lines, key=lambda line: line[1])
            ]
            strongest = max(line[3] for line in lines)

            for level_index, level in enumerate(snr_levels):
                noise = strongest / level
                errors = [[] for _ in truth]
                widths = [[] for _ in truth]
                sigmas = [[] for _ in truth]
                failures = 0

                for repeat in range(repeats):
                    spectrum = _measured_spectrum(
                        name, sample, axis_range, points, lines, noise, seed + 10000 * index + 100 * level_index + repeat
                    )

                    try:
                        fitted = _fit_centers(spectrum, region, peaks, "None", directory)

                        if len(fitted) != len(truth):
                            raise ValueError("The number of fitted peaks is not the number of lines.")
                    except (SpectraMapError, ValueError, RuntimeError):
                        failures += 1
                        continue

                    for position, (center, width, sigma) in enumerate(fitted):
                        errors[position].append(center - truth[position]["center"])
                        widths[position].append(width / truth[position]["fwhm"])
                        sigmas[position].append(sigma)

                for position, line in enumerate(truth):
                    rows.append(
                        _scenario_row(
                            name, "raman", sample, noise, line, repeats, failures,
                            errors[position], widths[position], sigmas[position],
                        )
                    )

    return rows


def _lorentzian_plus_constant(x, amplitude, center, fwhm, offset):
    half = 0.5 * fwhm

    return offset + amplitude * half**2 / ((x - center) ** 2 + half**2)


def independent_comparison(noise_levels, size, seed) -> list[dict]:
    """Agreement with a plain scipy fit of the same points and the same model.

    The comparison fit uses exactly the points of each pixel's fit window.
    The time per pixel of SpectraMap includes the peak-evidence scoring of
    every pixel, so the two timings are not like for like.
    """
    rows = []

    for noise in noise_levels:
        synthetic = make_tmd_map(
            size[0], size[1], seed=seed, drift_amplitude=2.0, noise=noise, e2g_height=0.0
        )
        _, calibrated = two_d.calibrate_map(synthetic.dataset, SILICON_POSITION, REFERENCE_RANGE)

        started = time.perf_counter()
        fit_map = two_d.fit_map(
            synthetic.dataset, REGION, calibrated=calibrated, peak_positions=[TARGET_POSITION]
        ).fit_result_map
        fit_seconds = time.perf_counter() - started

        status = np.asarray(fit_map.fit_status, dtype=object)
        pixels = np.argwhere(synthetic.truth["flake"] & (status == "valid"))
        center_differences, width_differences = [], []
        started = time.perf_counter()

        for y_index, x_index in pixels:
            axis = calibrated.calibrated_axes[y_index, x_index]
            inside = (axis >= fit_map.fit_minimum[y_index, x_index]) & (axis <= fit_map.fit_maximum[y_index, x_index])
            x_values = axis[inside]
            y_values = calibrated.spectra[y_index, x_index][inside]
            start = (np.ptp(y_values), x_values[np.argmax(y_values)], 5.0, np.min(y_values))

            try:
                parameters, _ = curve_fit(_lorentzian_plus_constant, x_values, y_values, p0=start, maxfev=4000)
            except (RuntimeError, ValueError):
                continue

            center_differences.append(abs(parameters[1] - fit_map.peak_position[y_index, x_index]))
            width_differences.append(abs(abs(parameters[2]) / fit_map.fwhm[y_index, x_index] - 1.0))

        independent_seconds = time.perf_counter() - started

        rows.append(
            {
                "noise": noise,
                "snr": synthetic.parameters["a1g_height"] / noise,
                "fitted_pixels": len(pixels),
                "compared_pixels": len(center_differences),
                "center_difference_median": float(np.median(center_differences)) if center_differences else math.nan,
                "center_difference_max": float(np.max(center_differences)) if center_differences else math.nan,
                "width_difference_median": float(np.median(width_differences)) if width_differences else math.nan,
                "width_difference_max": float(np.max(width_differences)) if width_differences else math.nan,
                "spectramap_ms_per_pixel": 1000.0 * fit_seconds / synthetic.dataset.metadata.pixel_count,
                "independent_ms_per_pixel": 1000.0 * independent_seconds / max(len(pixels), 1),
            }
        )

    return rows


def runtime_scaling(sizes, seed) -> list[dict]:
    """Time of the calibration and of the fit for several map sizes."""
    rows = []

    for size_x, size_y in sizes:
        synthetic = make_tmd_map(size_x, size_y, seed=seed, drift_amplitude=2.0, e2g_height=0.0)

        started = time.perf_counter()
        _, calibrated = two_d.calibrate_map(synthetic.dataset, SILICON_POSITION, REFERENCE_RANGE)
        calibration_seconds = time.perf_counter() - started

        started = time.perf_counter()
        two_d.fit_map(synthetic.dataset, REGION, calibrated=calibrated, peak_positions=[TARGET_POSITION])
        fit_seconds = time.perf_counter() - started

        pixels = size_x * size_y
        rows.append(
            {
                "size_x": size_x,
                "size_y": size_y,
                "pixels": pixels,
                "calibration_seconds": calibration_seconds,
                "fit_seconds": fit_seconds,
                "ms_per_pixel": 1000.0 * (calibration_seconds + fit_seconds) / pixels,
            }
        )

    return rows


def _environment() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def run_experiments(quick: bool = False, seed: int = 0) -> dict[str, list[dict]]:
    """Run all experiments on the full grid, or on a small grid with quick=True."""
    grid = QUICK_GRID if quick else FULL_GRID

    return {
        "recovery_vs_noise": recovery_vs_noise(grid["noise_levels"], grid["size"], seed),
        "overlap_bias": overlap_bias(grid["separations"], grid["multipliers"], grid["size"], seed),
        "calibration_accuracy": calibration_accuracy(
            grid["drift_amplitudes"], grid["silicon_heights"], grid["size"], seed
        ),
        "detection_performance": detection_performance(
            grid["detection_heights"], grid["detection_noise"], grid["detection_size"], grid["repeats"], seed
        ),
        "r_squared_limit": r_squared_limit(grid["r2_noise_levels"], grid["r2_limits"], grid["size"], seed),
        "scenario_recovery": scenario_recovery(
            grid["scenarios"], grid["noise_factors"], grid["scenario_repeats"], seed
        ),
        "pl_resolution": pl_resolution(
            grid["pl_separations_mev"], grid["pl_widths_mev"], grid["pl_repeats"], seed
        ),
        "independent_comparison": independent_comparison(grid["comparison_noise"], grid["size"], seed),
        "measured_recovery": measured_recovery(grid["measured_snr"], grid["measured_repeats"], seed),
        "runtime_scaling": runtime_scaling(grid["runtime_sizes"], seed),
    }


def write_results(results, directory, quick: bool = False, seed: int = 0) -> dict[str, Path]:
    """Write one CSV per experiment and a JSON summary of the run."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}

    for name, rows in results.items():
        path = folder / f"{name}.csv"

        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

        paths[name] = path

    summary_path = folder / "validation_summary.json"
    summary = {
        "application": {"name": "SpectraMap", "version": __version__},
        "environment": _environment(),
        "quick": quick,
        "seed": seed,
        "grid": QUICK_GRID if quick else FULL_GRID,
        "files": {name: path.name for name, path in paths.items()},
        "rows": {name: len(rows) for name, rows in results.items()},
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    paths["summary"] = summary_path

    return paths


def _cell(value) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def format_results(results) -> str:
    """Show every experiment as a plain-text table."""
    blocks = []

    for name, rows in results.items():
        lines = [f"{name} ({len(rows)} rows)"]
        columns = list(rows[0]) if rows else []
        cells = [[_cell(row[column]) for column in columns] for row in rows]
        widths = [max([len(column)] + [len(line[index]) for line in cells]) for index, column in enumerate(columns)]

        lines.append("  ".join(column.rjust(width) for column, width in zip(columns, widths)))
        lines += ["  ".join(cell.rjust(width) for cell, width in zip(line, widths)) for line in cells]
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)
