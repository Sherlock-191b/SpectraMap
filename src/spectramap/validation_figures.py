# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Figures of the validation experiments (no graphical interface needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter, ScalarFormatter

from .export.figure_saver import save_figure


def _column(rows, name):
    return np.array([row[name] for row in rows], dtype=float)


def _groups(rows, key):
    groups = {}

    for row in rows:
        groups.setdefault(row[key], []).append(row)

    return groups


def _new(columns, width=5.0, height=4.0):
    figure = Figure(figsize=(width * columns, height), layout="tight")

    return figure, figure.subplots(1, columns, squeeze=False)[0]


def plot_recovery_vs_noise(rows):
    figure, axes = _new(3)
    snr = _column(rows, "snr")

    axes[0].loglog(snr, _column(rows, "position_rmse"), "o-")
    axes[0].set_ylabel("Position RMSE (cm-1)")
    axes[1].semilogx(snr, _column(rows, "fwhm_bias_percent"), "o-")
    axes[1].set_ylabel("Width bias (%)")
    axes[2].semilogx(snr, _column(rows, "recovery_rate"), "o-")
    axes[2].set_ylabel("Fraction of pixels recovered")

    for axis in axes:
        axis.set_xlabel("Peak signal-to-noise")

    return figure


def plot_overlap_bias(rows):
    figure, axes = _new(1)

    for multiplier, group in _groups(rows, "window_multiplier").items():
        axes[0].plot(
            _column(group, "separation"), _column(group, "fwhm_bias_percent"), "o-", label=f"window {multiplier:g} x FWHM"
        )

    axes[0].set_xlabel("Distance to the neighbouring line (cm-1)")
    axes[0].set_ylabel("Width bias (%)")
    axes[0].legend()

    return figure


def plot_calibration_accuracy(rows):
    figure, axes = _new(1)

    for snr, group in _groups(rows, "snr").items():
        axes[0].plot(
            _column(group, "drift_amplitude"), _column(group, "residual_std"), "o-", label=f"reference S/N {snr:g}"
        )

    axes[0].set_xlabel("Drift amplitude (cm-1)")
    axes[0].set_ylabel("Residual after calibration, std (cm-1)")
    axes[0].legend()

    return figure


def plot_detection_performance(rows):
    figure, axes = _new(2)
    snr = _column(rows, "snr")
    positive = snr > 0

    for label in ("q10", "q01"):
        axes[0].semilogx(snr[positive], _column(rows, f"power_{label}")[positive], "o-", label=f"q <= {label[1:] and '0.' + label[1:]}")
        axes[1].semilogx(snr[positive], _column(rows, f"fdp_{label}")[positive], "o-", label=f"q <= {label[1:] and '0.' + label[1:]}")

    axes[1].axhline(0.10, linestyle="--", color="grey")
    axes[1].axhline(0.01, linestyle=":", color="grey")
    axes[0].set_ylabel("Fraction of real peaks detected")
    axes[1].set_ylabel("False discovery proportion")

    for axis in axes:
        axis.set_xlabel("Peak signal-to-noise")
        axis.legend()

    return figure


def plot_r_squared_limit(rows):
    figure, axes = _new(2)

    for snr, group in _groups(rows, "snr").items():
        limits = _column(group, "minimum_r_squared")
        axes[0].plot(limits, _column(group, "recovery_rate"), "o-", label=f"S/N {snr:g}")
        axes[1].plot(limits, _column(group, "fwhm_bias_percent"), "o-", label=f"S/N {snr:g}")

    axes[0].set_ylabel("Fraction of pixels recovered")
    axes[1].set_ylabel("Width bias (%)")

    for axis in axes:
        axis.set_xlabel("Minimum R squared")
        axis.legend()

    return figure


def plot_scenario_recovery(rows):
    figure, axes = _new(2, width=6.5, height=4.5)

    for name, group in _groups(rows, "scenario").items():
        snr = _column(group, "snr")
        axes[0].loglog(snr, _column(group, "center_rmse") / _column(group, "true_fwhm"), "o", label=name)
        axes[1].semilogx(snr, _column(group, "fwhm_bias_percent"), "o", label=name)

    axes[0].set_ylabel("Position RMSE / true linewidth")
    axes[1].set_ylabel("Width bias (%)")
    axes[1].legend(fontsize=6)

    for axis in axes:
        axis.set_xlabel("Line signal-to-noise")

    return figure


def plot_pl_resolution(rows):
    figure, axes = _new(2)
    ratio = _column(rows, "separation_over_width")
    width = _column(rows, "width_mev")

    for axis, key, title in (
        (axes[0], "exciton_rmse_mev", "Exciton position"),
        (axes[1], "trion_rmse_mev", "Trion position"),
    ):
        points = axis.scatter(ratio, _column(rows, key), c=width)
        axis.set_yscale("log")
        axis.set_xlabel("Separation / linewidth")
        axis.set_ylabel("RMSE (meV)")
        axis.set_title(title)
        axis.axvline(1.33, color="grey", linestyle="--")

    figure.colorbar(points, ax=axes[1], label="Linewidth (meV)")

    return figure


def plot_runtime_scaling(rows):
    figure, axes = _new(1)

    axes[0].semilogx(_column(rows, "pixels"), _column(rows, "ms_per_pixel"), "o-")
    axes[0].set_xlabel("Pixels in the map")
    axes[0].set_ylabel("Calibration and fit (ms per pixel)")

    return figure


# Signal-to-noise (line height / residual RMSE) of six measured Raman files.
MEASURED_SNR_RANGE = (14.0, 44.0)


def _snr_ticks(axis):
    axis.set_xticks([3, 5, 10, 20, 40, 80])
    axis.xaxis.set_major_formatter(ScalarFormatter())
    axis.xaxis.set_minor_formatter(NullFormatter())


def plot_measured_recovery(rows):
    figure, axes = _new(3, width=5.5, height=4.5)

    for scenario, group in _groups(rows, "scenario").items():
        for line, points in _groups(group, "line").items():
            snr = _column(points, "snr")
            label = f"{scenario}: {line}"
            axes[0].loglog(snr, _column(points, "center_rmse"), "o-", label=label)
            axes[1].semilogx(snr, _column(points, "fwhm_bias_percent"), "o-", label=label)
            axes[2].semilogx(snr, _column(points, "coverage_2sigma"), "o-", label=label)

    axes[0].set_ylabel("Position RMSE (cm-1)")
    axes[1].set_ylabel("Width bias (%)")
    axes[2].set_ylabel("Fraction of repeats within 2 sigma")
    axes[1].set_ylim(-25.0, 25.0)
    axes[1].set_ylabel("Width bias (%), clipped at +/-25")
    axes[2].axhline(0.95, linestyle="--", color="grey")
    axes[0].legend(fontsize=6)

    for axis in axes:
        _snr_ticks(axis)
        axis.axvspan(*MEASURED_SNR_RANGE, color="grey", alpha=0.15)
        axis.set_xlabel("Line signal-to-noise (shaded: measured spectra)")

    return figure


PLOTS = {
    "recovery_vs_noise": plot_recovery_vs_noise,
    "overlap_bias": plot_overlap_bias,
    "calibration_accuracy": plot_calibration_accuracy,
    "detection_performance": plot_detection_performance,
    "r_squared_limit": plot_r_squared_limit,
    "scenario_recovery": plot_scenario_recovery,
    "pl_resolution": plot_pl_resolution,
    "measured_recovery": plot_measured_recovery,
    "runtime_scaling": plot_runtime_scaling,
}


def write_figures(results, directory, figure_format: str = "png", dpi: int = 150) -> dict[str, Path]:
    """Write one figure for each experiment of results that has a plot."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}

    for name, plot in PLOTS.items():
        if results.get(name):
            paths[name] = save_figure(plot(results[name]), folder / f"{name}.{figure_format}", dpi)

    return paths
