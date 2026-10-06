from dataclasses import dataclass, field
import numpy as np

from ..core.data_models import HeaderMetadata

@dataclass
class ValidationItem:
    """Result of one validation check."""
    name: str
    valid: bool
    message: str
    severity: str = "error"

@dataclass
class DatasetValidationReport:
    """Combined validation result shown by Window 1."""
    is_valid: bool
    header_readable: bool
    x_length_valid: bool
    y_length_valid: bool
    dimensions_compatible: bool
    x_monotonic: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    items: list[ValidationItem] = field(default_factory=list)


def validate_header(metadata: HeaderMetadata) -> ValidationItem:
    """Validate dimensions and physical scan sizes in metadata."""
    valid = True
    messages: list[str] = []
    if metadata.size_x <= 0 or metadata.size_y <= 0 or metadata.size_graph <= 0:
        valid = False
        messages.append("SizeX, SizeY, and SizeGraph must be positive")
    if metadata.scan_width < 0 or metadata.scan_height < 0:
        valid = False
        messages.append("Scan width and height cannot be negative")
    message = "; ".join(messages) if messages else "Header dimensions and scan sizes are valid"
    return ValidationItem("header", valid, message)


def validate_x_axis(x_values, metadata: HeaderMetadata) -> list[ValidationItem]:
    """Validate X-axis length, finiteness, and monotonicity."""
    values = np.asarray(x_values)
    items = []
    length_valid = values.ndim == 1 and values.size == metadata.size_graph
    items.append(ValidationItem(
        "x_length", length_valid,
        f"X-axis contains {values.size}; expected {metadata.size_graph}"
    ))
    numeric_valid = values.ndim == 1 and np.issubdtype(values.dtype, np.number) and np.all(np.isfinite(values))
    items.append(ValidationItem("x_numeric", numeric_valid, "X-axis values are finite numeric values" if numeric_valid else "X-axis contains invalid values"))
    monotonic = False
    if values.ndim == 1 and values.size > 1 and numeric_valid:
        differences = np.diff(values)
        monotonic = bool(np.all(differences > 0) or np.all(differences < 0))
    items.append(ValidationItem("x_monotonic", monotonic, "X-axis is monotonic" if monotonic else "X-axis is not strictly monotonic"))
    return items


def validate_y_data(y_values, metadata: HeaderMetadata) -> list[ValidationItem]:
    """Validate flat Y-data length and numeric finiteness."""
    values = np.asarray(y_values)
    length_valid = values.ndim == 1 and values.size == metadata.expected_y_values
    numeric_valid = values.ndim == 1 and np.issubdtype(values.dtype, np.number) and np.all(np.isfinite(values))
    return [
        ValidationItem("y_length", length_valid, f"Y-data contains {values.size}; expected {metadata.expected_y_values}"),
        ValidationItem("y_numeric", numeric_valid, "Y-data values are finite numeric values" if numeric_valid else "Y-data contains invalid values"),
    ]


def validate_dataset(metadata: HeaderMetadata, x_values, y_values) -> DatasetValidationReport:
    """Run all structural checks and return a report for the GUI."""
    items = [validate_header(metadata)]
    items.extend(validate_x_axis(x_values, metadata))
    items.extend(validate_y_data(y_values, metadata))
    errors = [item.message for item in items if not item.valid and item.severity == "error"]
    x_length_valid = next(item.valid for item in items if item.name == "x_length")
    y_length_valid = next(item.valid for item in items if item.name == "y_length")
    x_monotonic = next(item.valid for item in items if item.name == "x_monotonic")
    header_valid = next(item.valid for item in items if item.name == "header")
    dimensions_compatible = header_valid and x_length_valid and y_length_valid
    return DatasetValidationReport(
        is_valid=not errors and x_monotonic,
        header_readable=header_valid,
        x_length_valid=x_length_valid,
        y_length_valid=y_length_valid,
        dimensions_compatible=dimensions_compatible,
        x_monotonic=x_monotonic,
        errors=errors,
        items=items,
    )