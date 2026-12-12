# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Exceptions raised by SpectraMap.

Every exception derives from SpectraMapError, so the GUI can catch one base
class and show a plain message instead of a traceback.
"""


class SpectraMapError(Exception):
    """Base class for all expected SpectraMap errors."""


class HeaderParseError(SpectraMapError):
    """Raised when a header cannot be parsed or required fields are missing."""


class FileDetectionError(SpectraMapError):
    """Raised when input files cannot be identified automatically."""


class DataValidationError(SpectraMapError, ValueError):
    """Raised when input values or metadata are invalid."""


class DataShapeError(DataValidationError):
    """Raised when array lengths or shapes do not match the scan metadata."""


class DuplicateXError(DataShapeError):
    """Raised when 1D data contains repeated x values.

    The GUI offers to cancel or to average the y values at repeated x.
    """

    def __init__(self, duplicate_count: int, message: str | None = None):
        self.duplicate_count = int(duplicate_count)

        super().__init__(
            message
            or (
                f"The x values contain {self.duplicate_count} repeated "
                "value(s). Cancel the import, or average the y values "
                "at each repeated x."
            )
        )


class FitError(SpectraMapError):
    """Raised when a spectrum fit cannot be completed."""


class CalibrationError(SpectraMapError):
    """Raised when spectral calibration cannot be applied."""


class ExportError(SpectraMapError):
    """Raised when an image or data export fails."""