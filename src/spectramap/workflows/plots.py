# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Draw a 1D analysis as a figure without any GUI."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from ..core.constants import FIT_INPUT_BASELINE_CORRECTED
from ..core.one_d_models import OneDAnalysisState

DATA_COLOR = "#222222"
FIT_COLOR = "#D62728"
BASELINE_COLOR = "#7F7F7F"
RESIDUAL_COLOR = "#555555"
COMPONENT_COLORS = ("#1F77B4", "#FF7F0E", "#2CA02C", "#9467BD", "#8C564B")
VIEW_MARGIN = 0.1
VALUE_MARGIN = 0.05


def _plotted_values(state: OneDAnalysisState) -> np.ndarray:
    """Return the values the fit used: corrected data when those were fitted."""
    fit = state.fit_result
    baseline = state.baseline_result

    if (
        fit is not None
        and fit.input_kind == FIT_INPUT_BASELINE_CORRECTED
        and baseline is not None
        and baseline.corrected_values is not None
    ):
        return baseline.corrected_values

    return state.dataset.y_values


def _view(x_values, y_values, bounds):
    """Return (x limits, y limits), zoomed to the ROI when there is one."""
    if bounds is None:
        low, high = float(np.min(x_values)), float(np.max(x_values))
        inside = np.ones(x_values.shape, dtype=bool)
    else:
        pad = VIEW_MARGIN * (bounds[1] - bounds[0])
        low, high = bounds[0] - pad, bounds[1] + pad
        inside = (x_values >= low) & (x_values <= high)

    values = y_values[inside]
    span = float(np.max(values) - np.min(values)) or 1.0
    margin = VALUE_MARGIN * span

    return (low, high), (float(np.min(values)) - margin, float(np.max(values)) + margin)


def build_fit_figure(state: OneDAnalysisState, title: str | None = None) -> Figure:
    """Return a figure of the data, the fit, its peaks and the residual.

    Without a fit the figure shows the data, and the baseline if one was
    applied. The figure is zoomed to the ROI when there is one.
    """
    dataset = state.dataset

    if dataset is None:
        raise ValueError("The analysis state has no dataset.")

    fit = state.fit_result
    x_values = dataset.x_values
    y_values = _plotted_values(state)
    baseline = state.baseline_result

    if fit is None:
        figure = Figure(figsize=(7.0, 4.0))
        axis = figure.add_subplot(111)
        residual_axis = None
    else:
        figure = Figure(figsize=(7.0, 5.5))
        grid = figure.add_gridspec(2, 1, height_ratios=(3, 1), hspace=0.06)
        axis = figure.add_subplot(grid[0])
        residual_axis = figure.add_subplot(grid[1], sharex=axis)

    axis.plot(x_values, y_values, color=DATA_COLOR, linewidth=1.0, label="Data")

    if fit is None and baseline is not None and baseline.baseline_values is not None:
        axis.plot(
            x_values, baseline.baseline_values, color=BASELINE_COLOR,
            linestyle=":", linewidth=1.2, label="Baseline",
        )

    if fit is not None:
        axis.plot(
            x_values, fit.total_fitted_curve, color=FIT_COLOR,
            linewidth=1.6, label="Total fit",
        )

        for index, curve in enumerate(fit.component_curves):
            axis.plot(
                x_values, curve, color=COMPONENT_COLORS[index % len(COMPONENT_COLORS)],
                linestyle="--", linewidth=1.2, label=f"Peak {index + 1}",
            )

        residual_axis.plot(x_values, fit.residual, color=RESIDUAL_COLOR, linewidth=0.9)
        residual_axis.axhline(0.0, color=BASELINE_COLOR, linewidth=0.6)
        residual_axis.set_ylabel("Residual")
        residual_axis.set_xlabel(dataset.x_axis_text)
        axis.tick_params(labelbottom=False)
    else:
        axis.set_xlabel(dataset.x_axis_text)

    axis.set_ylabel(dataset.y_axis_text)
    axis.set_title(title or dataset.dataset_name)
    axis.legend(frameon=False)

    x_limits, y_limits = _view(x_values, y_values, state.roi.normalized_bounds())
    axis.set_xlim(*x_limits)
    axis.set_ylim(*y_limits)

    return figure
