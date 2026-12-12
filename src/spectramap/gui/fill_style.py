# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Shared plot view, 'fill under peaks' settings, drawing and controls."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
)

VIEW_ORIGINAL = "Original data"
VIEW_FIT = "Original data + fit"
VIEW_COMPONENTS = "Original data + fit + components"
VIEW_MODES = (VIEW_ORIGINAL, VIEW_FIT, VIEW_COMPONENTS)

FILL_MODES = ("Off", "Components", "Total fit", "Both")


def shows_fit(view: str) -> bool:
    """Return whether the total fit is shown in this view."""
    return view in (VIEW_FIT, VIEW_COMPONENTS)


def shows_components(view: str) -> bool:
    """Return whether the individual components are shown."""
    return view == VIEW_COMPONENTS


@dataclass(frozen=True)
class FillSettings:
    mode: str = "Off"
    opacity: float = 0.25
    view: str = VIEW_ORIGINAL


def _baseline_array(baseline, x_values):
    if baseline is None:
        return np.zeros(x_values.shape, dtype=float)

    array = np.asarray(baseline, dtype=float)

    if array.ndim == 0:
        return np.full(x_values.shape, float(array))

    array = array.reshape(-1)

    if array.size != x_values.size:
        return np.zeros(x_values.shape, dtype=float)

    return array


def draw_peak_fill(
    axes,
    x_values,
    baseline,
    components,
    colors,
    total_curve=None,
    total_color="#D62728",
    settings=None,
    zorder=1.2,
):
    """Fill under peaks and return the created artists.

    components are peak-only curves (without baseline). Each is filled
    between the baseline and baseline + component. The total fit is filled
    between the baseline and the total curve. The chosen view decides what
    exists: no fit view means no fill, and a fit-only view fills the total.
    """
    settings = settings or FillSettings()
    mode = settings.mode

    if mode == "Off" or not shows_fit(settings.view):
        return []

    if not shows_components(settings.view):
        components = []
        mode = "Total fit"

    x = np.asarray(x_values, dtype=float).reshape(-1)
    base = _baseline_array(baseline, x)
    opacity = float(np.clip(settings.opacity, 0.0, 1.0))
    artists = []

    if mode in ("Total fit", "Both") and total_curve is not None:
        total = np.asarray(total_curve, dtype=float).reshape(-1)

        if total.size == x.size:
            finite = (
                np.isfinite(x) & np.isfinite(total) & np.isfinite(base)
            )
            alpha = opacity * 0.6 if mode == "Both" else opacity

            artists.append(
                axes.fill_between(
                    x,
                    base,
                    total,
                    where=finite,
                    interpolate=True,
                    color=total_color,
                    alpha=alpha,
                    linewidth=0.0,
                    zorder=zorder,
                )
            )

    if mode in ("Components", "Both"):
        for curve, color in zip(components, colors):
            if curve is None:
                continue

            values = np.asarray(curve, dtype=float).reshape(-1)

            if values.size != x.size:
                continue

            finite = (
                np.isfinite(x) & np.isfinite(values) & np.isfinite(base)
            )

            artists.append(
                axes.fill_between(
                    x,
                    base,
                    base + values,
                    where=finite,
                    interpolate=True,
                    color=color,
                    alpha=opacity,
                    linewidth=0.0,
                    zorder=zorder + 0.1,
                )
            )

    return artists


class FillControls(QGroupBox):
    """View, fill mode and opacity controls shared by every plot window."""

    changed = Signal()

    def __init__(self, parent=None, view=VIEW_ORIGINAL):
        super().__init__("Plot view and fill", parent)

        form = QFormLayout(self)

        self.view_combo = QComboBox()
        self.view_combo.addItems(VIEW_MODES)
        self.view_combo.setCurrentText(view)
        self.view_combo.setToolTip(
            "Original data + fit: adds the total fit.\n"
            "Original data: the measured spectrum only.\n"
            "Original data + fit + components: adds each peak."
        )

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(FILL_MODES)
        self.mode_combo.setCurrentText("Off")
        self.mode_combo.setToolTip(
            "Components: shade each peak down to the baseline.\n"
            "Total fit: shade the whole fitted curve down to the baseline.\n"
            "Both: total fit lightly, with the components on top.\n"
            "With a fit-only view, any fill shades the total fit."
        )

        self.opacity_spin = QDoubleSpinBox()
        self.opacity_spin.setDecimals(2)
        self.opacity_spin.setRange(0.05, 1.0)
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setValue(0.25)

        form.addRow("Show:", self.view_combo)
        form.addRow("Fill:", self.mode_combo)
        form.addRow("Opacity:", self.opacity_spin)

        self._refresh_enabled()

        self.view_combo.currentTextChanged.connect(self._on_changed)
        self.mode_combo.currentTextChanged.connect(self._on_changed)
        self.opacity_spin.valueChanged.connect(self._on_changed)

    def set_view(self, view: str):
        """Select a view without emitting a change (used for defaults)."""
        if view not in VIEW_MODES:
            return

        self.view_combo.blockSignals(True)
        self.view_combo.setCurrentText(view)
        self.view_combo.blockSignals(False)

        self._refresh_enabled()

    def _refresh_enabled(self):
        has_fit = shows_fit(self.view_combo.currentText())
        self.mode_combo.setEnabled(has_fit)
        self.opacity_spin.setEnabled(
            has_fit and self.mode_combo.currentText() != "Off"
        )

    def _on_changed(self, *_):
        self._refresh_enabled()
        self.changed.emit()

    def settings(self) -> FillSettings:
        return FillSettings(
            mode=self.mode_combo.currentText(),
            opacity=float(self.opacity_spin.value()),
            view=self.view_combo.currentText(),
        )