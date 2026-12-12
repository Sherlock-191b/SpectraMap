# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Names and units of the mapped fit properties.

Shared by the interactive heat-map window and the headless figures, so both
label a quantity the same way.
"""

from __future__ import annotations

QUANTITY_LABELS = {
    "peak_position": "Peak position",
    "fwhm": "FWHM",
    "peak_amplitude": "Peak amplitude",
    "peak_intensity": "Peak intensity",
    "peak_area": "Peak area",
    "fit_residual": "Fit residual",
    "r_squared": "R\u00b2",
}

DIMENSIONLESS_QUANTITIES = frozenset({"r_squared"})


def quantity_unit(quantity: str, metadata) -> str:
    """Return the display unit for a mapped property, from the header."""
    axis_unit = str(getattr(metadata, "x_axis_unit", "") or "").strip()
    data_unit = str(getattr(metadata, "data_unit", "") or "").strip()

    if quantity in {"peak_position", "fwhm"}:
        return axis_unit or "arb. units"

    if quantity in {"peak_amplitude", "peak_intensity", "fit_residual"}:
        return data_unit or "arb. units"

    if quantity == "peak_area" and axis_unit and data_unit:
        return f"{data_unit} \u00d7 {axis_unit}"

    return "arb. units"


def quantity_label(quantity: str) -> str:
    """Return the readable name of a mapped property."""
    return QUANTITY_LABELS.get(quantity) or quantity.replace("_", " ").capitalize()


def quantity_heading(quantity: str, metadata) -> str:
    """Return the name with its unit, for a colour-bar heading."""
    label = quantity_label(quantity)

    if quantity in DIMENSIONLESS_QUANTITIES:
        return label

    return f"{label} ({quantity_unit(quantity, metadata)})"
