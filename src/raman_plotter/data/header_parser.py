from pathlib import Path

from ..core.data_models import HeaderMetadata
from ..core.errors import HeaderParseError

_INT_FIELDS = {"SizeX", "SizeY", "SizeGraph"}
_FLOAT_FIELDS = {
    "ScanWidth", "ScanHeight", "ScanOriginX", "ScanOriginY", "ScanOriginZ"
}
_REQUIRED_FIELDS = {
    "SizeX", "SizeY", "SizeGraph", "ScanUnit", "ScanWidth", "ScanHeight",
    "ScanOriginX", "ScanOriginY", "ScanOriginZ", "XAxisUnit", "DataUnit",
}


def _read_header_text(path: Path) -> str:
    """Read a header using common instrument text encodings."""
    if not path.exists():
        raise HeaderParseError(f"Header file does not exist: {path}")

    if not path.is_file():
        raise HeaderParseError(f"Selected header path is not a file: {path}")

    encodings = [
        "utf-8-sig",
        "utf-16",
        "utf-16-le",
        "utf-16-be",
        "cp1252",
        "latin-1",
    ]

    last_error = None

    for encoding in encodings:
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError as error:
            last_error = error
        except OSError as error:
            raise HeaderParseError(
                f"Could not open header file:\n{path}\n\n"
                f"Operating-system error: {error}"
            ) from error

    raise HeaderParseError(
        f"Could not decode header file:\n{path}\n\n"
        f"Tried encodings: {', '.join(encodings)}"
    )


def read_key_value_lines(file_path: str | Path) -> dict[str, str]:
    """Read key-value pairs from an instrument header file."""
    path = Path(file_path).expanduser()

    text = _read_header_text(path)

    values: dict[str, str] = {}

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()

        # Remove a possible Unicode byte-order mark.
        line = line.lstrip("\ufeff")

        # Ignore empty lines.
        if not line:
            continue

        # Ignore comments.
        if line.startswith("//") or line.startswith("#"):
            continue

        # Ignore section names such as [Header].
        if line.startswith("[") and line.endswith("]"):
            continue

        # Ignore lines that are not key-value lines.
        if "=" not in line:
            continue

        key, raw_value = line.split("=", 1)

        key = key.strip()
        value = raw_value.strip()

        if not key:
            raise HeaderParseError(
                f"Empty header key on line {line_number}:\n{raw_line}"
            )

        values[key] = value

    return values


def convert_header_value(key: str, raw_value: str):
    """Convert a raw header value to int, float, or cleaned string."""
    value = raw_value.strip()
    if key in _INT_FIELDS:
        try:
            parsed = int(value)
        except ValueError as exc:
            raise HeaderParseError(f"Invalid integer for {key}: {raw_value!r}") from exc
        return parsed
    if key in _FLOAT_FIELDS:
        try:
            parsed = float(value)
        except ValueError as exc:
            raise HeaderParseError(f"Invalid number for {key}: {raw_value!r}") from exc
        return parsed
    return value


def validate_required_fields(raw_fields: dict[str, str]) -> bool:
    """Validate that all fields required to construct HeaderMetadata exist."""
    missing = sorted(_REQUIRED_FIELDS - raw_fields.keys())
    if missing:
        raise HeaderParseError(f"Missing required header fields: {', '.join(missing)}")
    return True


def parse_header(file_path: str | Path) -> HeaderMetadata:
    """Parse an instrument header and return HeaderMetadata."""
    path = Path(file_path).expanduser()

    raw_fields = read_key_value_lines(path)
    validate_required_fields(raw_fields)

    values = {
        key: convert_header_value(key, raw_value)
        for key, raw_value in raw_fields.items()
    }

    try:
        metadata = HeaderMetadata(
            size_x=values["SizeX"],
            size_y=values["SizeY"],
            size_graph=values["SizeGraph"],
            scan_unit=values["ScanUnit"],
            scan_width=values["ScanWidth"],
            scan_height=values["ScanHeight"],
            scan_origin_x=values["ScanOriginX"],
            scan_origin_y=values["ScanOriginY"],
            scan_origin_z=values["ScanOriginZ"],
            x_axis_unit=values["XAxisUnit"],
            data_unit=values["DataUnit"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise HeaderParseError(
            f"Invalid values in header file:\n{path}"
        ) from exc

    if metadata.size_x <= 0:
        raise HeaderParseError("SizeX must be greater than zero")

    if metadata.size_y <= 0:
        raise HeaderParseError("SizeY must be greater than zero")

    if metadata.size_graph <= 0:
        raise HeaderParseError("SizeGraph must be greater than zero")

    if metadata.scan_width < 0:
        raise HeaderParseError("ScanWidth cannot be negative")

    if metadata.scan_height < 0:
        raise HeaderParseError("ScanHeight cannot be negative")

    return metadata