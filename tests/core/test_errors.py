# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The error classes form one hierarchy so the GUI can catch them together."""

import pytest

from spectramap.core import errors


ALL_ERRORS = [
    "HeaderParseError",
    "FileDetectionError",
    "DataValidationError",
    "DataShapeError",
    "DuplicateXError",
    "FitError",
    "CalibrationError",
    "ExportError",
]


@pytest.mark.parametrize("name", ALL_ERRORS)
def test_every_error_derives_from_the_base_error(name):
    assert issubclass(getattr(errors, name), errors.SpectraMapError)


def test_validation_errors_are_also_value_errors():
    assert issubclass(errors.DataValidationError, ValueError)


def test_shape_and_duplicate_errors_are_validation_errors():
    assert issubclass(errors.DataShapeError, errors.DataValidationError)
    assert issubclass(errors.DuplicateXError, errors.DataShapeError)


def test_duplicate_x_error_has_default_message():
    assert str(errors.DuplicateXError(3))


def test_duplicate_x_error_uses_custom_message():
    assert str(errors.DuplicateXError(2, "custom text")) == "custom text"


def test_one_handler_catches_every_error():
    for name in ALL_ERRORS:
        error_class = getattr(errors, name)
        error = error_class(2) if name == "DuplicateXError" else error_class("x")

        with pytest.raises(errors.SpectraMapError):
            raise error
