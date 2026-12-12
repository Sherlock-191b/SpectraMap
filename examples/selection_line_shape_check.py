# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Check automatic peak-count selection on synthetic spectra of known line shape.

Builds spectra with one, two or three peaks (Lorentzian, Gaussian or
pseudo-Voigt lines, 0.6 to 3 linewidths apart, signal-to-noise ratios of 30 and
1000, two noise seeds) and compares the recommended peak count with the true
count, once with the fitted line shape matching the data and once with
Lorentzians fitted to every spectrum.

Run from the project root, after installing SpectraMap:

    python examples/selection_line_shape_check.py

It takes a few minutes and prints one line per combination of data line shape
and fitted line shape, then the totals for matching and mismatched shapes.
"""

from collections import Counter

import numpy as np

from spectramap.analysis.one_d_auto_selection import run_auto_selection

HALF_WIDTH_FACTOR = 4.0 * float(np.log(2.0))
LINEWIDTH = 4.0
HEIGHTS = (1000.0, 700.0, 400.0)
OFFSETS = {1: (0.0,), 2: (-0.5, 0.5), 3: (-1.0, 0.0, 1.0)}
CONFIGURATIONS = ((1, 0.0), (2, 0.6), (2, 1.0), (2, 3.0), (3, 1.0), (3, 3.0))
SIGNAL_TO_NOISE = (30, 1000)
SEEDS = (1, 2)
COMBINATIONS = (
    ("Lorentzian", "Lorentzian"),
    ("Gaussian", "Gaussian"),
    ("Pseudo-Voigt", "Pseudo-Voigt"),
    ("Gaussian", "Lorentzian"),
    ("Pseudo-Voigt", "Lorentzian"),
)


def line_profile(kind, x_values, centre):
    scaled = (x_values - centre) / LINEWIDTH
    lorentzian = 1.0 / (1.0 + 4.0 * scaled * scaled)
    gaussian = np.exp(-HALF_WIDTH_FACTOR * scaled * scaled)

    if kind == "Lorentzian":
        return lorentzian

    if kind == "Gaussian":
        return gaussian

    return 0.5 * lorentzian + 0.5 * gaussian


def synthetic_spectrum(kind, count, spacing, signal_to_noise, seed):
    x_values = np.linspace(0.0, 100.0, 801)
    y_values = np.full_like(x_values, 20.0)

    for height, offset in zip(HEIGHTS, OFFSETS[count]):
        centre = 50.0 + offset * spacing * LINEWIDTH
        y_values = y_values + height * line_profile(kind, x_values, centre)

    noise = np.random.default_rng(seed).normal(
        0.0,
        HEIGHTS[0] / signal_to_noise,
        x_values.size,
    )

    return x_values, y_values + noise


def classify(chosen, true_count):
    if chosen == true_count:
        return "exact"

    return "over" if chosen > true_count else "under"


def main():
    totals = {"matched": Counter(), "mismatched": Counter()}

    for data_kind, fit_kind in COMBINATIONS:
        counts = Counter()

        for count, spacing in CONFIGURATIONS:
            for signal_to_noise in SIGNAL_TO_NOISE:
                for seed in SEEDS:
                    x_values, y_values = synthetic_spectrum(
                        data_kind, count, spacing, signal_to_noise, seed
                    )
                    outcome = run_auto_selection(
                        x_values, y_values, fit_kind, "Constant"
                    )
                    counts[classify(outcome["recommended_peak_count"], count)] += 1

        group = "matched" if data_kind == fit_kind else "mismatched"
        totals[group].update(counts)
        print(
            f"data {data_kind:<13} fitted {fit_kind:<13} "
            f"exact {counts['exact']:>2} over {counts['over']:>2} under {counts['under']:>2}"
        )

    for group, counts in totals.items():
        print(
            f"{group}: {sum(counts.values())} spectra, exact {counts['exact']}, "
            f"over {counts['over']}, under {counts['under']}"
        )


if __name__ == "__main__":
    main()
