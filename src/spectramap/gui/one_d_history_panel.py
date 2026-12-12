# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class OneDHistoryPanel(QWidget):
    """Display workflow actions and provide Undo and Redo controls."""

    undo_requested = Signal()

    redo_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)

        self._create_ui()

    def _create_ui(self):
        """Create compact workflow-history controls."""
        layout = QVBoxLayout(
            self
        )

        layout.setContentsMargins(
            8,
            4,
            8,
            6,
        )

        layout.setSpacing(
            4
        )

        button_row = QHBoxLayout()

        self.undo_button = QPushButton(
            "Undo"
        )

        self.redo_button = QPushButton(
            "Redo"
        )

        self.undo_button.setEnabled(
            False
        )

        self.redo_button.setEnabled(
            False
        )

        self.summary_label = QLabel(
            "No workflow actions recorded."
        )

        self.summary_label.setStyleSheet(
            "color: #666666;"
        )

        self.undo_button.clicked.connect(
            self.undo_requested.emit
        )

        self.redo_button.clicked.connect(
            self.redo_requested.emit
        )

        button_row.addWidget(
            self.undo_button
        )

        button_row.addWidget(
            self.redo_button
        )

        button_row.addStretch(
            1
        )

        button_row.addWidget(
            self.summary_label
        )

        self.history_list = QListWidget()

        self.history_list.setMinimumHeight(
            90
        )

        self.history_list.setMaximumHeight(
            135
        )

        layout.addLayout(
            button_row
        )

        layout.addWidget(
            self.history_list
        )

    def set_history_entries(
        self,
        entries: list[dict[str, str | bool]],
    ):
        """Refresh visible workflow entries."""
        self.history_list.clear()

        if not entries:
            self.summary_label.setText(
                "No workflow actions recorded."
            )

            return

        current_count = 0

        for entry in entries:
            timestamp = str(
                entry.get(
                    "timestamp",
                    "",
                )
            )

            action_name = str(
                entry.get(
                    "action_name",
                    "",
                )
            )

            active = bool(
                entry.get(
                    "active",
                    False,
                )
            )

            prefix = "●" if active else "○"

            item = QListWidgetItem(
                f"{prefix} {timestamp}  {action_name}"
            )

            if active:
                current_count += 1

                item.setToolTip(
                    "Current analysis state"
                )

            self.history_list.addItem(
                item
            )

        self.summary_label.setText(
            f"{len(entries)} workflow state(s)"
        )

        if current_count:
            self.history_list.setCurrentRow(
                max(
                    0,
                    self.history_list.count() - 1,
                )
            )

    def set_undo_redo_state(
        self,
        can_undo: bool,
        can_redo: bool,
    ):
        """Enable only available history-navigation actions."""
        self.undo_button.setEnabled(
            bool(can_undo)
        )

        self.redo_button.setEnabled(
            bool(can_redo)
        )