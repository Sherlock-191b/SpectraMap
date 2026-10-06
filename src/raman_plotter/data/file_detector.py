
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

from ..core.errors import FileDetectionError
from .header_parser import parse_header

@dataclass
class FileDetectionResult:
    """Candidate file assignment and evidence returned by folder detection."""
    header_path: Path | None = None
    x_path: Path | None = None
    y_path: Path | None = None
    confidence: str = "Low"
    warnings: list[str] = field(default_factory=list)
    candidate_scores: dict[str, dict[str, float]] = field(default_factory=dict)


def _numeric_values(file_path: str | Path) -> np.ndarray | None:
    """Read a numeric file while tolerating common text encodings."""
    path = Path(file_path).expanduser()

    if not path.exists() or not path.is_file():
        return None

    encodings = [
        "utf-8-sig",
        "utf-16",
        "utf-16-le",
        "utf-16-be",
        "cp1252",
        "latin-1",
    ]

    for encoding in encodings:
        try:
            text = path.read_text(encoding=encoding)
            values = np.fromstring(text, sep=" ")
            if values.size == 0:
                values = np.fromstring(
                    text.replace(",", " "),
                    sep=" ",
                )
            if values.size and np.all(np.isfinite(values)):
                return values.astype(float)
        except (UnicodeDecodeError, OSError, ValueError):
            continue

    return None


def is_header_candidate(file_path: str | Path) -> bool:
    """Return True if a file contains the expected header fields."""
    path = Path(file_path).expanduser()

    if not path.exists() or not path.is_file():
        return False

    encodings = [
        "utf-8-sig",
        "utf-16",
        "utf-16-le",
        "utf-16-be",
        "cp1252",
        "latin-1",
    ]

    text = None

    for encoding in encodings:
        try:
            text = path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
        except OSError:
            return False

    if text is None:
        return False

    required_markers = {
        "SizeX",
        "SizeY",
        "SizeGraph",
        "ScanWidth",
        "ScanHeight",
    }

    found_markers = set()

    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("\ufeff")

        if "=" not in line:
            continue

        key = line.split("=", 1)[0].strip()
        found_markers.add(key)

    return required_markers.issubset(found_markers)


def is_x_axis_candidate(file_path: str | Path, expected_length: int) -> bool:
    """Return True for a finite, one-dimensional, monotonic numeric axis."""
    values = _numeric_values(file_path)
    if values is None or values.size != expected_length:
        return False
    if values.size < 2:
        return True
    differences = np.diff(values)
    return bool(np.all(differences > 0) or np.all(differences < 0))


def is_y_data_candidate(file_path: str | Path, expected_length: int) -> bool:
    """Return True when numeric content has the expected flattened Y length."""
    values = _numeric_values(file_path)
    return values is not None and values.size == expected_length


def calculate_detection_confidence(result: FileDetectionResult) -> str:
    """Assign High, Medium, or Low confidence from assignment completeness."""
    if result.header_path and result.x_path and result.y_path and not result.warnings:
        return "High"
    if result.header_path and (result.x_path or result.y_path):
        return "Medium"
    return "Low"


def detect_files(folder_path: str | Path) -> FileDetectionResult:
    """Detect the three input files using content and header dimensions."""
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileDetectionError(f"Folder does not exist: {folder}")
    candidates = [path for path in folder.iterdir() if path.is_file()]
    result = FileDetectionResult()
    header_candidates = [path for path in candidates if is_header_candidate(path)]
    if not header_candidates:
        result.warnings.append("No header candidate was found")
        result.confidence = calculate_detection_confidence(result)
        return result
    if len(header_candidates) > 1:
        result.warnings.append("Multiple header candidates were found")
    result.header_path = header_candidates[0]
    try:
        metadata = parse_header(result.header_path)
    except Exception as exc:
        result.warnings.append(f"Header candidate could not be parsed: {exc}")
        result.confidence = calculate_detection_confidence(result)
        return result
    expected_x = metadata.size_graph
    expected_y = metadata.expected_y_values
    numeric_candidates = []
    for path in candidates:
        if path == result.header_path:
            continue
        values = _numeric_values(path)
        if values is None:
            continue
        numeric_candidates.append((path, values))
        differences = np.diff(values) if values.size > 1 else np.array([])
        monotonic = values.size > 1 and (np.all(differences > 0) or np.all(differences < 0))
        result.candidate_scores[str(path)] = {
            "x_length_match": float(values.size == expected_x),
            "y_length_match": float(values.size == expected_y),
            "monotonic": float(monotonic),
        }
    x_candidates = [path for path, _ in numeric_candidates if is_x_axis_candidate(path, expected_x)]
    y_candidates = [path for path, _ in numeric_candidates if is_y_data_candidate(path, expected_y)]
    if len(x_candidates) == 1:
        result.x_path = x_candidates[0]
    elif len(x_candidates) > 1:
        result.x_path = x_candidates[0]
        result.warnings.append("Multiple X-axis candidates were found")
    else:
        result.warnings.append(f"No X-axis candidate with {expected_x} values was found")
    if len(y_candidates) == 1:
        result.y_path = y_candidates[0]
    elif len(y_candidates) > 1:
        result.y_path = y_candidates[0]
        result.warnings.append("Multiple Y-data candidates were found")
    else:
        result.warnings.append(f"No Y-data candidate with {expected_y} values was found")
    result.confidence = calculate_detection_confidence(result)
    return result