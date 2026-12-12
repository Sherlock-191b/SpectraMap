# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Unsupported-model error of the spectrum fitter."""

import pytest

from spectramap.analysis.spectrum_fitter import _parameter_names


@pytest.mark.parametrize("model", ["Cubic", "", "gaussian-ish"])
def test_an_unsupported_model_is_named_in_the_error(model):
    with pytest.raises(ValueError, match=f"Unsupported fitting model: {model}"):
        _parameter_names(model, "Polynomial degree 2")
