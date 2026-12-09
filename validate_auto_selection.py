"""Validate automatic peak-count selection on synthetic spectra.

Run from the project root:
    python validate_auto_selection.py          (quick set, ~20 cases)
    python validate_auto_selection.py --full   (all combinations)
"""

import contextlib
import io
import itertools
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, "src")

import numpy as np
from PySide6.QtWidgets import QApplication

from spectramap.analysis.one_d_model_selection import estimate_noise
from spectramap.gui.one_d_deconvolution_window import (
    OneDDeconvolutionWindow,
)

app = QApplication.instance() or QApplication([])


def lorentzian(x, center, fwhm, height):
    return height / (1.0 + (2.0 * (x - center) / fwhm) ** 2)


def gaussian(x, center, fwhm, height):
    return height * np.exp(-4.0 * np.log(2.0) * ((x - center) / fwhm) ** 2)


SHAPES = {
    "Lorentzian": lorentzian,
    "Gaussian": gaussian,
    "Pseudo-Voigt": lambda x, c, w, h: (
        0.5 * lorentzian(x, c, w, h) + 0.5 * gaussian(x, c, w, h)
    ),
}

RELATIVE_HEIGHTS = [1.0, 0.7, 0.5]


def make_spectrum(shape, peak_count, spacing, snr, x_scale, y_scale, seed):
    rng = np.random.default_rng(seed)

    x = np.linspace(0.0, 100.0, 600)
    fwhm = 8.0

    centers = 50.0 + spacing * fwhm * (
        np.arange(peak_count) - (peak_count - 1) / 2.0
    )

    y = np.zeros_like(x)

    for center, relative in zip(centers, RELATIVE_HEIGHTS):
        y += SHAPES[shape](x, center, fwhm, relative * snr)

    y += rng.normal(0.0, 1.0, x.size)

    return x * x_scale, y * y_scale


def run_case(generate_shape, fit_model, peak_count, spacing, snr,
             x_scale=1.0, y_scale=1.0, seed=0):
    x, y = make_spectrum(
        generate_shape, peak_count, spacing, snr, x_scale, y_scale, seed
    )

    window = OneDDeconvolutionWindow(x, y, "x", "y", "synthetic")

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            window._run_auto_selection(fit_model, "Constant")
    except Exception as exc:
        return f"error: {exc}"

    run_case.last_window = window

    return window.recommended_peak_count


def _fmt(value):
    return "-" if value is None else f"{value:.3g}"


def print_details(window):
    results = getattr(window, "auto_results", {})
    decisions = getattr(window, "auto_decisions", {})

    noise = estimate_noise(window.x_values, window.y_values)
    floor = window.x_values.size * noise * noise

    for count in sorted(results):
        result = results[count]
        previous = results.get(count - 1)

        removed = None

        if (
            previous is not None
            and previous.rss is not None
            and result.rss is not None
            and previous.rss > floor
        ):
            removed = (previous.rss - result.rss) / (previous.rss - floor)

        decision = decisions.get(count)

        print(
            f"    count={count} rss/floor={_fmt(result.rss / floor)} "
            f"dBIC={_fmt(result.bic_improvement)} "
            f"removed={_fmt(removed)} DW={_fmt(result.durbin_watson)} "
            f"unresolved={result.unresolved_overlap_count} -> "
            f"{decision.reason if decision else '-'}"
        )

    chosen = results.get(window.recommended_peak_count)

    if chosen is not None:
        print(
            "    chosen peaks (center, fwhm, height):",
            [
                (
                    round(peak.center, 2),
                    round(peak.fwhm, 2),
                    round(peak.height, 1),
                )
                for peak in chosen.peak_results
            ],
        )


def main():
    full = "--full" in sys.argv[1:]
    diagnose = "--diagnose" in sys.argv[1:]
    mismatch_only = "--mismatch" in sys.argv[1:]

    combos = [
        ("Lorentzian", "Lorentzian"),
        ("Pseudo-Voigt", "Lorentzian"),
    ]
    snrs = [30.0, 3000.0]

    if full:
        combos += [("Gaussian", "Gaussian"), ("Pseudo-Voigt", "Pseudo-Voigt")]
        snrs = [30.0, 300.0, 3000.0]

    if mismatch_only:
        combos = [("Pseudo-Voigt", "Lorentzian")]

    rows = []

    for (shape, model), snr in itertools.product(combos, snrs):
        for peak_count in (1, 2, 3):
            spacings = [1.5] if peak_count == 1 else [1.5, 0.9]

            for spacing in spacings:
                chosen = run_case(shape, model, peak_count, spacing, snr)
                rows.append((shape, model, peak_count, spacing, snr, chosen))
                print(
                    f"true={peak_count} spacing={spacing} snr={snr:g} "
                    f"data={shape} fit={model} -> {chosen}",
                    flush=True,
                )

                if diagnose and chosen != peak_count:
                    print_details(run_case.last_window)

    correct = sum(1 for row in rows if row[2] == row[5])
    over = sum(
        1 for row in rows
        if isinstance(row[5], int) and row[5] > row[2]
    )
    under = sum(
        1 for row in rows
        if isinstance(row[5], int) and row[5] < row[2]
    )

    print()
    print(f"cases={len(rows)} correct={correct} over={over} under={under}")

    base = run_case("Lorentzian", "Lorentzian", 2, 1.5, 300.0)
    scaled = run_case(
        "Lorentzian", "Lorentzian", 2, 1.5, 300.0,
        x_scale=1000.0, y_scale=1.0e6,
    )

    print(f"scale check: original={base} rescaled={scaled}")


if __name__ == "__main__":
    main()