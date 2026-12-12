# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""A readable Markdown report of the validation results."""

from __future__ import annotations

from pathlib import Path

from . import __version__
from .validation import _cell, _environment

DESCRIPTIONS = {
    "recovery_vs_noise": (
        "Recovery of an isolated peak against noise",
        "A synthetic 2D Raman map of an isolated A1g-like line with known position, width and height, "
        "with the per-pixel axis drift removed by calibration against the silicon line. The rows give how "
        "many flake pixels were recovered, the false positives outside the flake, and the position, width "
        "and height errors (bias is the median error, rmse the root mean square) as the noise grows. "
        "snr is the peak height divided by the noise standard deviation.",
    ),
    "overlap_bias": (
        "Bias from a neighbouring line",
        "The same peak with a neighbouring E2g-like line at several distances and with several fit windows "
        "(multiplier times the initial FWHM, limited to the region). The width and height biases show how "
        "the tail of a neighbour distorts a one-peak fit.",
    ),
    "calibration_accuracy": (
        "Accuracy of the axis calibration",
        "Residual between the per-pixel axis offset found by the calibration and the true drift, for several "
        "drift sizes and strengths of the reference line.",
    ),
    "detection_performance": (
        "Performance of the peak-evidence test",
        "Power (fraction of real peak pixels detected), false discovery proportion and false positive rate at "
        "the false-discovery limits q = 0.10 and q = 0.01. Height 0 is pure noise: the power columns are then "
        "false detections.",
    ),
    "r_squared_limit": (
        "Effect of the minimum R squared",
        "How many pixels are accepted, and how accurate they are, for several minimum R squared limits at "
        "several noise levels.",
    ),
    "scenario_recovery": (
        "1D scenarios of the measured archive",
        "Synthetic 1D spectra of the sample types of the measured archive, fitted through the same workflow "
        "as spectramap-cli fit1d. reported_center_error is the mean 1 sigma uncertainty reported by the fit "
        "and coverage_2sigma is the fraction of repeats whose true error was within twice that value (about "
        "0.95 is expected when the line model is right). PL rows are scored against the composite band, so "
        "constant offsets there reflect the single-peak model.",
    ),
    "pl_resolution": (
        "Resolving an exciton and a trion",
        "Two-peak fits of an exciton and a lower-energy trion (30 percent as high and 10 percent broader) for "
        "several separations and linewidths. Errors are fitted minus true, in meV.",
    ),
    "independent_comparison": (
        "Comparison with an independent fit",
        "The fitted peaks compared with a plain scipy least-squares fit of the same points with the same "
        "model; the differences should be at numerical precision. The time per pixel of SpectraMap includes "
        "the peak-evidence scoring of every pixel, so the two timings are not like for like.",
    ),
    "measured_recovery": (
        "Spectra matched to the measured data",
        "Synthetic 1D spectra built from the fitted widths, line height ratios and axis spacing of real "
        "measurements, at a range of signal-to-noise values (the shaded band in the figure is the range "
        "measured in six real spectra). snr is the line height divided by the noise standard deviation; "
        "the fit is the same as in the 1D scenarios.",
    ),
    "runtime_scaling": (
        "Runtime",
        "Time for calibration and fitting of a map as its size grows.",
    ),
}

LIMITATIONS = """## Known limitations

- A neighbouring line whose tail overlaps the fit window biases the width and height of a one-peak fit; a narrower fit window reduces the bias.
- The minimum R squared acts as a hidden signal-to-noise cut-off. Lowering it keeps fits of weaker peaks, but fits of very noisy peaks are not reliable even when they are accepted.
- An exciton and a trion that are closer than about one linewidth cannot be separated by a two-peak fit, although the fit reports no failure.
- The reported uncertainties are statistical 1 sigma values from the fit. They do not include the error caused by a line shape that differs from the fitted model.
- A 1D fit of a peak lower than about five times the noise is reported with a warning, but its position and width remain unreliable.
"""


def _table(rows) -> str:
    columns = list(rows[0])
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    lines += ["| " + " | ".join(_cell(row[column]) for column in columns) + " |" for row in rows]

    return "\n".join(lines)


def format_report(results, environment, quick, seed, figure_names=()) -> str:
    """Build the Markdown text of the report."""
    grid = "quick grid" if quick else "full grid"
    parts = [
        f"# SpectraMap validation report\n\nSpectraMap {__version__}; seed {seed}; {grid}.\n\n"
        + "\n".join(f"- {key}: {value}" for key, value in environment.items())
        + f"\n\nReproduce with `spectramap-cli validate --output-dir <folder> --seed {seed}"
        + (" --quick" if quick else "")
        + "`."
    ]

    for name, rows in results.items():
        title, text = DESCRIPTIONS.get(
            name, (name.replace("_", " ").capitalize(), "No description is available for this experiment.")
        )
        parts.append(f"## {title}\n\n`{name}`\n\n{text}")

        if name in figure_names:
            parts.append(f"![{title}]({name}.png)")

        parts.append(_table(rows) if rows else "No rows were produced.")

    parts.append(LIMITATIONS)

    return "\n\n".join(parts) + "\n"


def write_report(results, directory, quick: bool = False, seed: int = 0) -> Path:
    """Write validation_report.md next to the result tables and figures."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)

    figure_names = {name for name in results if (folder / f"{name}.png").exists()}
    path = folder / "validation_report.md"
    path.write_text(format_report(results, _environment(), quick, seed, figure_names), encoding="utf-8")

    return path
