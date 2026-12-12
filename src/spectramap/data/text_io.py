# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Shared text reading and number parsing for the data loaders."""

from __future__ import annotations

import codecs
from collections.abc import Iterable
from pathlib import Path

import numpy as np

_UTF16_BOMS = (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)

MAXIMUM_REPORTED_PROBLEMS = 5


def decode_text(raw: bytes) -> str:
    """Decode bytes from a typical instrument or spreadsheet text export."""
    if raw.startswith(_UTF16_BOMS):
        return raw.decode("utf-16")

    # UTF-16 without a byte-order mark has a zero in every other byte.
    sample = raw[:2000]
    half = len(sample) // 2

    if half and sample[1::2].count(0) > half * 0.4:
        return raw.decode("utf-16-le", errors="replace")

    if half and sample[0::2].count(0) > half * 0.4:
        return raw.decode("utf-16-be", errors="replace")

    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue

    return raw.decode("latin-1")


def read_text_file(
    file_path: str | Path,
    error_class: type[Exception],
    description: str = "data file",
) -> str:
    """Read a text file, raising error_class with a plain message on failure."""
    path = Path(file_path).expanduser()

    if not path.exists():
        raise error_class(f"The {description} does not exist:\n{path}")

    if not path.is_file():
        raise error_class(f"The selected {description} is not a file:\n{path}")

    try:
        raw = path.read_bytes()
    except OSError as error:
        raise error_class(
            f"Could not open the {description}:\n{path}\n\n"
            f"Operating-system error: {error}"
        ) from error

    return decode_text(raw)


def looks_like_text(file_path: str | Path, sample_size: int = 4096) -> bool:
    """Return True when the start of a file looks like text, not binary data."""
    try:
        with open(Path(file_path).expanduser(), "rb") as handle:
            sample = handle.read(sample_size)
    except OSError:
        return False

    if not sample:
        return False

    if sample.startswith(_UTF16_BOMS):
        return True

    if sample.count(0):
        half = len(sample) // 2
        return bool(
            half
            and (
                sample[1::2].count(0) > half * 0.4
                or sample[0::2].count(0) > half * 0.4
            )
        )

    control = sum(
        1 for value in sample if value < 9 or (13 < value < 32 and value != 27)
    )

    return control / len(sample) < 0.05


def _tokens(text: str) -> list[str]:
    """Split text into number tokens. Commas and semicolons separate values."""
    return text.replace(",", " ").replace(";", " ").split()


def parse_numbers(text: str) -> np.ndarray:
    """Parse separated numbers into a flat float array.

    Raises ValueError that names the first value that is not a number.
    """
    tokens = _tokens(text)

    if not tokens:
        raise ValueError("No numeric values were found")

    try:
        return np.array(tokens, dtype=float)
    except ValueError:
        for position, token in enumerate(tokens, start=1):
            try:
                float(token)
            except ValueError:
                raise ValueError(
                    f"'{token}' (value number {position}) is not a number"
                ) from None

        raise


def try_parse_numbers(text: str) -> np.ndarray | None:
    """Return parsed numbers, or None when the text is not purely numeric."""
    try:
        return parse_numbers(text)
    except ValueError:
        return None


def parse_numeric_cells(
    cells: Iterable[str],
    column_name: str,
    decimal_comma: bool = False,
) -> np.ndarray:
    """Convert table cells to floats.

    Raises ValueError that lists the first few problem rows.
    """
    values: list[float] = []
    problems: list[str] = []

    for row_number, cell in enumerate(cells, start=1):
        text = str(cell).strip()

        if not text:
            problems.append(f"row {row_number} is empty")
            continue

        try:
            value = float(text.replace(",", ".") if decimal_comma else text)
        except ValueError:
            problems.append(f"row {row_number}: '{text}' is not a number")
            continue

        if not np.isfinite(value):
            problems.append(f"row {row_number}: '{text}' is not finite")
            continue

        values.append(value)

    if problems:
        shown = "; ".join(problems[:MAXIMUM_REPORTED_PROBLEMS])
        extra = len(problems) - MAXIMUM_REPORTED_PROBLEMS
        more = f" (and {extra} more)" if extra > 0 else ""

        raise ValueError(
            f"Column '{column_name}' has {len(problems)} invalid "
            f"value(s): {shown}{more}"
        )

    return np.asarray(values, dtype=float)