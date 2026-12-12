# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Editable table of starting values for peak fits (manual seeding)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
)


class SeedTable(QTableWidget):
    """One row per peak: Center, Height, FWHM, Mixing.

    A ticked cell means that value is held fixed during the fit. A blank
    height, FWHM or mixing is estimated automatically.
    """

    COLUMNS = ("center", "height", "fwhm", "mixing")

    def __init__(self, parent=None):
        super().__init__(0, len(self.COLUMNS), parent)

        self.setHorizontalHeaderLabels(
            ["Center", "Height", "FWHM", "Mixing"]
        )

        self.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        self.setMinimumHeight(140)

        self.setMaximumHeight(190)

        self.syncing = False

    def show_mixing(self, visible: bool):
        self.setColumnHidden(3, not visible)

    def set_seeds(self, count: int, seeds: list[dict]):
        """Fill the table with count rows from seed dictionaries."""
        self.syncing = True

        self.clearContents()

        self.setRowCount(int(count))

        for row in range(int(count)):
            seed = seeds[row] if row < len(seeds) else {}

            for column, name in enumerate(self.COLUMNS):
                value = seed.get(name)

                item = QTableWidgetItem(
                    "" if value is None else f"{float(value):.6g}"
                )

                item.setFlags(
                    item.flags()
                    | Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemIsEditable
                )

                item.setCheckState(Qt.CheckState.Unchecked)

                self.setItem(row, column, item)

        self.syncing = False

    def read_seeds(
        self,
        count: int,
        uses_mixing: bool,
        x_min: float | None = None,
        x_max: float | None = None,
    ) -> list[dict]:
        """Return seed_parameters entries; raise ValueError with a reason."""
        if self.rowCount() != int(count):
            raise ValueError(
                "The seed table does not match the peak count. "
                "Click Fill Automatically."
            )

        entries = []

        for row in range(int(count)):
            entry = {}

            for column, name in enumerate(self.COLUMNS):
                if name == "mixing" and not uses_mixing:
                    continue

                item = self.item(row, column)

                text = item.text().strip() if item is not None else ""

                fixed = (
                    item is not None
                    and item.checkState() == Qt.CheckState.Checked
                )

                if not text:
                    if name == "center":
                        raise ValueError(
                            f"Peak {row + 1} needs a center."
                        )

                    if fixed:
                        raise ValueError(
                            f"Peak {row + 1}: the fixed {name} "
                            "needs a value."
                        )

                    continue

                try:
                    value = float(text)

                except ValueError:
                    raise ValueError(
                        f"Peak {row + 1}: '{text}' is not a "
                        f"number for {name}."
                    ) from None

                if not np.isfinite(value):
                    raise ValueError(
                        f"Peak {row + 1}: the {name} must be "
                        "a finite number."
                    )

                if (
                    name == "center"
                    and x_min is not None
                    and x_max is not None
                    and not (x_min <= value <= x_max)
                ):
                    raise ValueError(
                        f"Peak {row + 1}: the center {value:g} is "
                        f"outside the fitting range "
                        f"({x_min:g} to {x_max:g})."
                    )

                if name == "fwhm" and value <= 0.0:
                    raise ValueError(
                        f"Peak {row + 1}: the FWHM must be positive."
                    )

                if name == "mixing" and not (0.0 <= value <= 1.0):
                    raise ValueError(
                        f"Peak {row + 1}: the mixing must be "
                        "between 0 and 1."
                    )

                entry[name] = value

                if fixed:
                    entry[f"fixed_{name}"] = True

            entries.append(entry)

        return entries