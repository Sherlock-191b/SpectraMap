class HeaderParseError(Exception):
    """Raised when a header cannot be parsed or required fields are missing."""

class FileDetectionError(Exception):
    """Raised when input files cannot be identified automatically."""

class DataValidationError(Exception):
    """Raised when input values or metadata are invalid."""

class DataShapeError(DataValidationError):
    """Raised when array lengths or shapes do not match the scan metadata."""

class FitError(Exception):
    """Raised when a spectrum fit cannot be completed."""

class ExportError(Exception):
    """Raised when an image or data export fails."""