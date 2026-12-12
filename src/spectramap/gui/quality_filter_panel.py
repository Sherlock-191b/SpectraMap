# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
)

# (false-discovery-rate limit, confidence text). Index 3 is the default.
DETECTION_LEVELS = (
    (0.10, "90%"),
    (0.05, "95%"),
    (0.02, "98%"),
    (0.01, "99%"),
    (0.005, "99.5%"),
    (0.001, "99.9%"),
    (0.0001, "99.99%"),
)

DEFAULT_DETECTION_INDEX = 3
DEFAULT_MINIMUM_R_SQUARED = 0.90


class QualityFilterPanel(QGroupBox):
    """Sliders and a checkbox that filter the displayed map without refitting."""

    detection_limit_changed = Signal(float)
    minimum_r_squared_changed = Signal(float)
    valid_only_changed = Signal(bool)

    def __init__(self, plot_settings=None, parent=None):
        super().__init__("Quality filters", parent)

        initial_q = getattr(plot_settings, "detection_q_limit", None)
        initial_r2 = getattr(
            plot_settings,
            "minimum_r_squared",
            DEFAULT_MINIMUM_R_SQUARED,
        )

        self.detection_slider = QSlider(Qt.Orientation.Horizontal)
        self.detection_slider.setRange(0, len(DETECTION_LEVELS) - 1)
        self.detection_slider.setValue(
            self._index_for_limit(initial_q)
        )
        self.detection_slider.setTickPosition(
            QSlider.TickPosition.TicksBelow
        )
        self.detection_slider.setTickInterval(1)

        self.r_squared_slider = QSlider(Qt.Orientation.Horizontal)
        self.r_squared_slider.setRange(0, 100)
        self.r_squared_slider.setValue(
            int(round(float(initial_r2 or 0.0) * 100))
        )

        self.detection_label = QLabel()
        self.r_squared_label = QLabel()
        self.summary_label = QLabel("No map yet.")
        self.summary_label.setWordWrap(True)

        self.defaults_button = QPushButton("Reset filters to defaults")

        self.valid_only_check = QCheckBox("Show only valid pixels")
        self.valid_only_check.setChecked(
            bool(getattr(plot_settings, "show_valid_only", False))
        )
        self.valid_only_check.setToolTip(
            "Hide skipped, failed, unprocessed, and low-R\u00b2 pixels."
        )

        self.detection_slider.setToolTip(
            "Higher confidence keeps only pixels with stronger statistical "
            "evidence of a real peak. No refitting is needed."
        )
        self.r_squared_slider.setToolTip(
            "Hide fitted pixels whose R\u00b2 is below this value."
        )

        layout = QVBoxLayout(self)
        layout.setSpacing(4)
        layout.addWidget(self.detection_label)
        layout.addWidget(self.detection_slider)
        layout.addWidget(self.r_squared_label)
        layout.addWidget(self.r_squared_slider)
        layout.addWidget(self.valid_only_check)
        layout.addWidget(self.summary_label)

        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.defaults_button)
        layout.addLayout(row)

        self.detection_slider.valueChanged.connect(
            self._on_detection_changed
        )
        self.r_squared_slider.valueChanged.connect(
            self._on_r_squared_changed
        )
        self.defaults_button.clicked.connect(self.reset_to_defaults)
        self.valid_only_check.toggled.connect(
            self.valid_only_changed.emit
        )

        self._update_labels()

    @staticmethod
    def _index_for_limit(limit) -> int:
        if limit is None:
            return DEFAULT_DETECTION_INDEX

        distances = [
            abs(level - float(limit))
            for level, _ in DETECTION_LEVELS
        ]
        return int(distances.index(min(distances)))

    def detection_limit(self) -> float:
        return DETECTION_LEVELS[self.detection_slider.value()][0]

    def minimum_r_squared(self) -> float:
        return self.r_squared_slider.value() / 100.0

    def _update_labels(self):
        limit, confidence = DETECTION_LEVELS[
            self.detection_slider.value()
        ]
        self.detection_label.setText(
            f"Detection confidence: {confidence} "
            f"(false-discovery rate \u2264 {limit * 100:g}%)"
        )
        self.r_squared_label.setText(
            f"Minimum R\u00b2: {self.minimum_r_squared():.2f}"
        )

    def _on_detection_changed(self, *_):
        self._update_labels()
        self.detection_limit_changed.emit(self.detection_limit())

    def _on_r_squared_changed(self, *_):
        self._update_labels()
        self.minimum_r_squared_changed.emit(self.minimum_r_squared())

    def reset_to_defaults(self):
        self.detection_slider.setValue(DEFAULT_DETECTION_INDEX)
        self.r_squared_slider.setValue(
            int(round(DEFAULT_MINIMUM_R_SQUARED * 100))
        )
        self.valid_only_check.setChecked(False)

    def set_detection_available(self, available: bool):
        """Disable the confidence slider when no detection data exists."""
        self.detection_slider.setEnabled(bool(available))

        if not available:
            self.detection_label.setText(
                "Detection confidence: not available for this map"
            )
        else:
            self._update_labels()

    def set_summary(self, summary):
        """Show live pixel counts reported by the heat-map canvas."""
        if not summary:
            self.summary_label.setText("No map yet.")
            return

        self.summary_label.setText(
            f"Shown {summary['shown']} of {summary['total']} pixels. "
            f"No peak: {summary['no_peak']}. "
            f"Failed: {summary['failed']}. "
            f"Hidden by R\u00b2: {summary['hidden_by_r_squared']}. "
            f"Hidden by confidence: {summary['hidden_by_confidence']}. "
            f"Masked: {summary['masked']}."
        )
