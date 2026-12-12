# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Names and units of the mapped fit properties."""

from types import SimpleNamespace

import pytest

from spectramap.visualization.quantity_labels import (
    quantity_heading,
    quantity_label,
    quantity_unit,
)


def header(axis="1/cm", data="counts"):
    return SimpleNamespace(x_axis_unit=axis, data_unit=data)


@pytest.mark.parametrize("quantity, expected", [
    ("peak_position", "1/cm"), ("fwhm", "1/cm"),
    ("peak_amplitude", "counts"), ("peak_intensity", "counts"), ("fit_residual", "counts"),
    ("peak_area", "counts \u00d7 1/cm"),
    ("r_squared", "arb. units"), ("anything_else", "arb. units"),
])
def test_units_come_from_the_header(quantity, expected):
    assert quantity_unit(quantity, header()) == expected


@pytest.mark.parametrize("metadata", [header("", ""), header(None, None), SimpleNamespace(), header("  ", "  ")])
@pytest.mark.parametrize("quantity", ["peak_position", "peak_amplitude", "peak_area"])
def test_missing_units_become_arbitrary_units(quantity, metadata):
    assert quantity_unit(quantity, metadata) == "arb. units"


@pytest.mark.parametrize("axis, data", [("1/cm", ""), ("", "counts")])
def test_an_area_needs_both_units(axis, data):
    assert quantity_unit("peak_area", header(axis, data)) == "arb. units"


def test_labels_are_readable_with_a_fallback():
    assert quantity_label("fwhm") == "FWHM"
    assert quantity_label("peak_position") == "Peak position"
    assert quantity_label("r_squared") == "R\u00b2"
    assert quantity_label("fit_something_else") == "Fit something else"


def test_headings_carry_the_unit_except_for_dimensionless_quantities():
    assert quantity_heading("peak_position", header()) == "Peak position (1/cm)"
    assert quantity_heading("peak_area", header()) == "Peak area (counts \u00d7 1/cm)"
    assert quantity_heading("r_squared", header()) == "R\u00b2"
