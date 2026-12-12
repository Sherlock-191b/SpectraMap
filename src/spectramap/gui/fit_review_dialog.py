# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..analysis.batch_refit import (
    DEFAULT_REFIT_STATUSES,
    REVIEW_STATUSES,
    STATUS_DESCRIPTIONS,
    STRATEGIES,
    count_statuses,
    estimate_pixel_noise,
    find_flagged_pixels,
    refit_flagged_pixels,
    refit_weak_peaks,
    restore_snapshot,
)


class FitReviewDialog(QDialog):
    """Review flagged pixels and refit them in one batch (undoable)."""

    def __init__(self, heatmap_window):
        super().__init__(heatmap_window)

        self.heatmap_window = heatmap_window
        self.application_dataset = heatmap_window.application_dataset
        self._last_summary = None

        self.setWindowTitle("Review and refit flagged pixels")
        self.resize(640, 420)

        self._create_ui()
        self.refresh_counts()

    def _create_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        intro = QLabel(
            "Pick which flagged pixels to refit. Each one is refitted "
            "starting from its nearest valid neighbours. A pixel is "
            "replaced only if the new fit is valid; all others keep "
            "their previous result. The whole batch can be undone."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["Refit", "Status", "Pixels", "Meaning"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        layout.addWidget(self.table, 1)

        form = QFormLayout()
        self.strategy_combo = QComboBox()

        for key, label in STRATEGIES.items():
            self.strategy_combo.addItem(label, key)

        self.skip_masked_check = QCheckBox("Skip masked pixels")
        self.skip_masked_check.setChecked(True)

        form.addRow("Method:", self.strategy_combo)
        form.addRow(self.skip_masked_check)
        layout.addLayout(form)

        self.rescue_group = QGroupBox(
            "Rescue weak peaks (no peak / low signal pixels)"
        )
        rescue_form = QFormLayout(self.rescue_group)

        rescue_note = QLabel(
            "Fits the pixels the statistical screening rejected, using "
            "the target position and the typical width of the valid "
            "pixels. A fit is kept only if it passes every limit below. "
            "Rescued pixels are marked weak_peak and can be undone."
        )
        rescue_note.setWordWrap(True)
        rescue_form.addRow(rescue_note)

        height_range, noise = self._weak_peak_scale()
        self._height_range = height_range

        self.rescue_height_slider = QSlider(Qt.Orientation.Horizontal)
        self.rescue_height_slider.setRange(0, 1000)

        self.rescue_height_spin = QDoubleSpinBox()
        self.rescue_height_spin.setDecimals(4)
        self.rescue_height_spin.setRange(0.0, height_range)
        self.rescue_height_spin.setSingleStep(height_range / 200.0)

        height_row = QHBoxLayout()
        height_row.addWidget(self.rescue_height_slider, 1)
        height_row.addWidget(self.rescue_height_spin)
        rescue_form.addRow("Minimum height:", height_row)

        if np.isfinite(noise) and noise > 0.0:
            noise_text = (
                f"Typical noise {noise:.4g}; "
                f"3 x noise = {3.0 * noise:.4g}. "
                f"Slider range: 0 to {height_range:.4g} "
                "(spread of the spectra inside the ROI)."
            )
        else:
            noise_text = "Typical noise could not be estimated."

        noise_label = QLabel(noise_text)
        noise_label.setWordWrap(True)
        rescue_form.addRow(noise_label)

        self.rescue_snr_spin = QDoubleSpinBox()
        self.rescue_snr_spin.setDecimals(1)
        self.rescue_snr_spin.setRange(0.0, 50.0)
        self.rescue_snr_spin.setValue(3.0)
        self.rescue_snr_spin.setSuffix(" x noise")
        rescue_form.addRow("Minimum height / noise:", self.rescue_snr_spin)

        self.rescue_tolerance_spin = QDoubleSpinBox()
        self.rescue_tolerance_spin.setDecimals(2)
        self.rescue_tolerance_spin.setRange(0.1, 5.0)
        self.rescue_tolerance_spin.setValue(1.0)
        self.rescue_tolerance_spin.setSuffix(" x FWHM")
        rescue_form.addRow(
            "Position tolerance:", self.rescue_tolerance_spin
        )

        self.rescue_button = QPushButton("Rescue weak peaks")
        rescue_form.addRow(self.rescue_button)

        self.rescue_height_slider.valueChanged.connect(
            self._on_height_slider_changed
        )
        self.rescue_height_spin.valueChanged.connect(
            self._on_height_spin_changed
        )
        self.rescue_button.clicked.connect(self._run_rescue)

        if getattr(self._primary_map(), "components", None):
            self.rescue_group.setEnabled(False)
            self.rescue_group.setToolTip(
                "Weak-peak rescue is available for single-peak maps."
            )

        layout.addWidget(self.rescue_group)

        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        buttons = QHBoxLayout()
        self.run_button = QPushButton("Refit selected pixels")
        self.undo_button = QPushButton("Undo last batch")
        self.close_button = QPushButton("Close")
        self.undo_button.setEnabled(False)

        self.run_button.clicked.connect(self._run)
        self.undo_button.clicked.connect(self._undo)
        self.close_button.clicked.connect(self.close)

        buttons.addWidget(self.run_button)
        buttons.addWidget(self.undo_button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

    def _primary_map(self):
        maps = list(self.application_dataset.peak_result_maps or [])

        if maps:
            return maps[0]

        return self.application_dataset.fit_result_map

    def refresh_counts(self):
        counts = count_statuses(self._primary_map())

        rows = [
            status
            for status in REVIEW_STATUSES
            if counts.get(status, 0) > 0
        ]

        self.table.setRowCount(len(rows))

        for row, status in enumerate(rows):
            check = QCheckBox()
            check.setChecked(status in DEFAULT_REFIT_STATUSES)
            check.setProperty("status", status)
            self.table.setCellWidget(row, 0, check)

            self.table.setItem(row, 1, QTableWidgetItem(status))
            self.table.setItem(
                row, 2, QTableWidgetItem(str(counts[status]))
            )
            self.table.setItem(
                row,
                3,
                QTableWidgetItem(STATUS_DESCRIPTIONS.get(status, "")),
            )

        self.table.resizeColumnsToContents()

        valid = counts.get("valid", 0)
        total = sum(counts.values())
        self.summary_label.setText(
            f"{valid} of {total} pixels are valid. "
            f"{sum(counts.get(s, 0) for s in REVIEW_STATUSES)} are flagged."
        )
        self.run_button.setEnabled(bool(rows))

    def _selected_statuses(self):
        statuses = []

        for row in range(self.table.rowCount()):
            check = self.table.cellWidget(row, 0)

            if check is not None and check.isChecked():
                statuses.append(check.property("status"))

        return statuses

    def _run(self):
        statuses = self._selected_statuses()

        if not statuses:
            QMessageBox.information(
                self, "Nothing selected", "Tick at least one status."
            )
            return

        masked = (
            getattr(self.application_dataset, "masked_pixels", None)
            if self.skip_masked_check.isChecked()
            else None
        )

        pixels = find_flagged_pixels(self._primary_map(), statuses, masked)

        if not pixels:
            self.summary_label.setText("No pixels match the selection.")
            return

        progress = QProgressDialog(
            "Refitting flagged pixels...",
            "Cancel",
            0,
            len(pixels),
            self,
        )
        progress.setWindowTitle("Batch refit")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)

        def on_progress(done, total):
            progress.setValue(done)
            QApplication.processEvents()

        summary = refit_flagged_pixels(
            self.application_dataset,
            pixels,
            strategy=self.strategy_combo.currentData(),
            progress_callback=on_progress,
            cancel_check=progress.wasCanceled,
        )

        progress.close()

        self._last_summary = summary
        self.undo_button.setEnabled(True)

        self.heatmap_window.canvas.render()
        self.refresh_counts()

        state = "cancelled; " if summary.cancelled else ""
        self.summary_label.setText(
            f"{state}Recovered {summary.recovered} of "
            f"{summary.attempted} flagged pixels. "
            + self.summary_label.text()
        )

    def _weak_peak_scale(self):
        """Return (height range, typical noise) from the loaded spectra."""
        dataset = self.application_dataset.spectral_dataset
        settings = self.application_dataset.fit_settings or {}

        spectra = np.asarray(dataset.spectra)
        axis = np.asarray(dataset.spectral_axis, dtype=float).reshape(-1)
        points = spectra.shape[-1]

        low = settings.get("roi_minimum")
        high = settings.get("roi_maximum")
        mask = np.ones(points, dtype=bool)

        if low is not None and high is not None and axis.size == points:
            inside = (axis >= min(low, high)) & (axis <= max(low, high))

            if int(inside.sum()) >= 5:
                mask = inside

        flat = spectra.reshape(-1, points)
        index = np.unique(
            np.linspace(
                0,
                flat.shape[0] - 1,
                min(300, flat.shape[0]),
            ).astype(int)
        )

        sample = np.asarray(flat[index][:, mask], dtype=float)
        finite = sample[np.isfinite(sample)]

        span = (
            float(finite.max() - finite.min()) if finite.size else 1.0
        )

        if not np.isfinite(span) or span <= 0.0:
            span = 1.0

        noises = [
            estimate_pixel_noise(axis, flat[i], low, high) for i in index
        ]
        noises = [value for value in noises if np.isfinite(value)]
        noise = float(np.median(noises)) if noises else float("nan")

        return span, noise

    def _on_height_slider_changed(self, position):
        value = self._height_range * position / 1000.0
        self.rescue_height_spin.blockSignals(True)
        self.rescue_height_spin.setValue(value)
        self.rescue_height_spin.blockSignals(False)

    def _on_height_spin_changed(self, value):
        position = int(round(1000.0 * value / self._height_range))
        self.rescue_height_slider.blockSignals(True)
        self.rescue_height_slider.setValue(position)
        self.rescue_height_slider.blockSignals(False)

    def _run_rescue(self):
        masked = (
            getattr(self.application_dataset, "masked_pixels", None)
            if self.skip_masked_check.isChecked()
            else None
        )

        pixels = find_flagged_pixels(
            self._primary_map(),
            ("no_peak", "low_signal"),
            masked,
        )

        if not pixels:
            self.summary_label.setText(
                "No no-peak or low-signal pixels to rescue."
            )
            return

        progress = QProgressDialog(
            "Rescuing weak peaks...",
            "Cancel",
            0,
            len(pixels),
            self,
        )
        progress.setWindowTitle("Weak-peak rescue")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)

        def on_progress(done, total):
            progress.setValue(done)
            QApplication.processEvents()

        summary = refit_weak_peaks(
            self.application_dataset,
            pixels,
            minimum_height=self.rescue_height_spin.value(),
            minimum_snr=self.rescue_snr_spin.value(),
            position_tolerance=self.rescue_tolerance_spin.value(),
            progress_callback=on_progress,
            cancel_check=progress.wasCanceled,
        )

        progress.close()

        if summary.attempted == 0:
            self.summary_label.setText(
                "Nothing was attempted. The map needs valid pixels "
                "so the typical peak width can be learned from them."
            )
            return

        self._last_summary = summary
        self.undo_button.setEnabled(True)

        self.heatmap_window.canvas.render()
        self.refresh_counts()

        state = "cancelled; " if summary.cancelled else ""
        self.summary_label.setText(
            f"{state}Rescued {summary.recovered} of "
            f"{summary.attempted} candidate pixels. "
            + self.summary_label.text()
        )

    def _undo(self):
        if self._last_summary is None:
            return

        restore_snapshot(
            self._last_summary.result_maps, self._last_summary.snapshot
        )
        self._last_summary = None
        self.undo_button.setEnabled(False)

        self.heatmap_window.canvas.render()
        self.refresh_counts()
