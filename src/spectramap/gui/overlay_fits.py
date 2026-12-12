# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Fit curves for the overlay window: provider, scaling and drawing."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import to_rgb

from ..analysis.fitting_models import evaluate_baseline
from ..visualization.overlay_style import (
    NORMALIZATIONS,
    fit_y_to_x_window,
    scaling_basis,
)
from .fill_style import draw_peak_fill, shows_components, shows_fit


def _pixel_axis(dataset, row, column):
    if dataset.is_calibrated and dataset.calibrated_dataset is not None:
        return np.asarray(
            dataset.calibrated_dataset.calibrated_axes[row, column, :],
            dtype=float,
        ).reshape(-1)

    return np.asarray(
        dataset.spectral_dataset.spectral_axis,
        dtype=float,
    ).reshape(-1)


def _finite_or_zero(value) -> float:
    number = 0.0 if value is None else float(value)
    return number if np.isfinite(number) else 0.0


def _deconvolution_fit(dataset, maps, row, column, x_values):
    from ..analysis.two_d_deconvolution import _component_curve

    components = list(maps[0].components)
    curves = []

    for index, component in enumerate(components):
        if index >= len(maps):
            break

        source = maps[index]
        values = [
            float(source.peak_position[row, column]),
            float(source.fwhm[row, column]),
            float(source.peak_amplitude[row, column]),
        ]

        if not all(np.isfinite(values)):
            continue

        curves.append(
            np.asarray(
                _component_curve(x_values, component, *values),
                dtype=float,
            )
        )

    if not curves:
        return None

    total = None
    stored = getattr(maps[0], "total_fitted_curves", None)

    if stored is not None:
        candidate = np.asarray(stored[row, column, :], dtype=float)

        if candidate.size == x_values.size and np.any(
            np.isfinite(candidate)
        ):
            total = candidate

    baseline = None

    if total is not None:
        baseline = total - np.sum(curves, axis=0)

    return {
        "x": x_values,
        "total": total,
        "baseline": baseline,
        "components": curves,
    }


def _single_peak_fit(dataset, maps, row, column, x_values):
    baseline_type = str(
        (dataset.fit_settings or {}).get("baseline_type", "Constant")
    )

    components = []
    baseline = None

    for fit_map in maps:
        curves = getattr(fit_map, "fitted_curves", None)

        if curves is None:
            continue

        if str(fit_map.fit_status[row, column]) != "valid":
            continue

        fitted = np.asarray(curves[row, column, :], dtype=float)
        peak = float(fit_map.peak_position[row, column])

        if fitted.size != x_values.size or not np.isfinite(peak):
            continue

        this_baseline = evaluate_baseline(
            x_values,
            peak,
            baseline_type,
            _finite_or_zero(fit_map.baseline[row, column]),
            _finite_or_zero(fit_map.baseline_slope[row, column]),
            _finite_or_zero(fit_map.baseline_curvature[row, column]),
        )

        if baseline is None:
            baseline = this_baseline

        components.append(fitted - this_baseline)

    if not components:
        return None

    return {
        "x": x_values,
        "total": baseline + np.sum(components, axis=0),
        "baseline": baseline,
        "components": components,
    }


def make_fit_provider(application_dataset):
    """Return provider(row, column) -> fit dict, or None when no fit."""

    def provider(row, column):
        try:
            maps = list(application_dataset.peak_result_maps or [])

            if not maps:
                maps = [application_dataset.fit_result_map]

            x_values = _pixel_axis(application_dataset, row, column)

            if getattr(maps[0], "components", None):
                return _deconvolution_fit(
                    application_dataset, maps, row, column, x_values
                )

            return _single_peak_fit(
                application_dataset, maps, row, column, x_values
            )
        except (IndexError, ValueError, TypeError, AttributeError):
            return None

    return provider


def _normalization_terms(y_values, style, x_values=None):
    """Return (shift, scale) so that normalized = (y - shift) * scale.

    With x_values, only the points inside the style's X limits count.
    """
    y_values = np.asarray(y_values, dtype=float)

    if x_values is None:
        basis = y_values[np.isfinite(y_values)]
    else:
        basis = scaling_basis(x_values, y_values, style)

    if basis.size == 0:
        return 0.0, 1.0

    if style.normalization == NORMALIZATIONS[1]:
        peak = float(np.max(np.abs(basis)))
        return (0.0, 1.0 / peak) if peak > 0 else (0.0, 1.0)

    if style.normalization == NORMALIZATIONS[2]:
        low = float(np.min(basis))
        high = float(np.max(basis))
        return (low, 1.0 / (high - low)) if high > low else (0.0, 1.0)

    return 0.0, 1.0


def prepared_fits(entries, spectrum_provider, fit_provider, style):
    """Return (entry, x, total, baseline, components) per fitted pixel.

    Uses the same per-spectrum normalization and stacking offset as
    prepared_curves(), so fits stay aligned with their spectra.
    """
    terms = []
    heights = []

    for entry in entries:
        x_values, y_values = spectrum_provider(entry.row, entry.column)
        x_values = np.asarray(x_values, dtype=float)
        y_values = np.asarray(y_values, dtype=float)

        shift, scale = _normalization_terms(y_values, style, x_values)
        normalized = (y_values - shift) * scale
        finite = scaling_basis(x_values, normalized, style)

        if finite.size:
            heights.append(float(finite.max() - finite.min()))

        terms.append((entry, shift, scale))

    step = style.offset * (max(heights) if heights else 0.0)
    result = []

    for index, (entry, shift, scale) in enumerate(terms):
        fit = fit_provider(entry.row, entry.column)

        if fit is None:
            continue

        lift = index * step
        x_values = np.asarray(fit["x"], dtype=float)

        def convert(values):
            if values is None:
                return None

            return (np.asarray(values, dtype=float) - shift) * scale + lift

        total = convert(fit.get("total"))
        baseline = convert(fit.get("baseline"))
        components = [
            np.asarray(curve, dtype=float) * scale
            for curve in (fit.get("components") or [])
            if curve is not None
        ]

        if baseline is None:
            baseline = np.full(x_values.shape, lift, dtype=float)

        result.append((entry, x_values, total, baseline, components))

    return result


def _mix(color, target: str, amount: float):
    red, green, blue = to_rgb(color)
    goal = 1.0 if target == "white" else 0.0

    return (
        red + (goal - red) * amount,
        green + (goal - green) * amount,
        blue + (goal - blue) * amount,
    )


def draw_overlay_fits(axes, fits, style, settings):
    """Draw fits on top of the overlay according to the chosen view."""
    if not shows_fit(settings.view):
        return

    for entry, x_values, total, baseline, components in fits:
        fit_color = _mix(entry.color, "black", 0.45)
        shades = [
            _mix(entry.color, "white", amount)
            for amount in (0.30, 0.50, 0.65)
        ]
        component_colors = [
            shades[index % len(shades)]
            for index in range(len(components))
        ]

        if total is not None:
            axes.plot(
                x_values,
                total,
                color=fit_color,
                linewidth=max(0.8, style.line_width),
                linestyle="-",
                zorder=3,
            )

        if shows_components(settings.view):
            for curve, color in zip(components, component_colors):
                axes.plot(
                    x_values,
                    baseline + curve,
                    color=color,
                    linewidth=max(0.6, style.line_width * 0.8),
                    linestyle="--",
                    zorder=2.5,
                )

        draw_peak_fill(
            axes,
            x_values,
            baseline,
            components,
            component_colors,
            total_curve=total,
            total_color=fit_color,
            settings=settings,
        )

    fit_y_to_x_window(axes, style)
