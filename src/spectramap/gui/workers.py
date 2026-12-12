# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from PySide6.QtCore import QObject, Signal, Slot

import numpy as np

from ..analysis.fit_worker import (
    fit_dataset,
    fit_dataset_for_peaks,
)
from ..data.data_loader import (
    load_complete_dataset,
)
from ..data.file_detector import (
    detect_files,
)

from ..analysis.two_d_calibration import (
    calibrate_dataset,
    create_calibrated_fitting_dataset,
)


class CalibrationWorker(QObject):
    """Calibrate every pixel outside the GUI thread."""

    completed = Signal(object, object)
    failed = Signal(str)

    def __init__(self, dataset, method, calibration_arguments):
        super().__init__()

        self.dataset = dataset
        self.method = method
        self.calibration_arguments = dict(
            calibration_arguments
        )

    @Slot()
    def run(self):
        try:
            calibration_map = calibrate_dataset(
                self.dataset,
                method=self.method,
                **self.calibration_arguments,
            )

            valid_count = int(
                np.count_nonzero(
                    calibration_map.status == "valid"
                )
            )

            if valid_count == 0:
                raise ValueError(
                    "Calibration did not produce any valid pixels."
                )

            calibrated = create_calibrated_fitting_dataset(
                self.dataset,
                calibration_map,
            )

            self.completed.emit(
                calibration_map,
                calibrated,
            )

        except Exception as exc:
            self.failed.emit(str(exc))

class FileDetectionWorker(QObject):
    """Run content-based folder detection outside the GUI thread."""

    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, folder_path):
        super().__init__()

        self.folder_path = folder_path

    @Slot()
    def run(self):
        try:
            self.completed.emit(
                detect_files(self.folder_path)
            )
        except Exception as exc:
            self.failed.emit(str(exc))


class DataLoadingWorker(QObject):
    """Load and validate the three input files outside the GUI thread."""

    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        header_path,
        x_path,
        y_path,
        ordering="spectrum_per_pixel",
    ):
        super().__init__()

        self.header_path = header_path
        self.x_path = x_path
        self.y_path = y_path
        self.ordering = ordering

    @Slot()
    def run(self):
        try:
            self.completed.emit(
                load_complete_dataset(
                    self.header_path,
                    self.x_path,
                    self.y_path,
                    self.ordering,
                )
            )
        except Exception as exc:
            self.failed.emit(str(exc))


class FittingWorker(QObject):
    """Fit every pixel outside the GUI thread and report progress."""

    progress_changed = Signal(int, int)
    status_changed = Signal(str)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        dataset,
        model_name,
        fit_settings=None,
    ):
        super().__init__()

        self.dataset = dataset
        self.model_name = model_name
        self.fit_settings = (
            fit_settings or {}
        )

        self._cancel_requested = False

    def request_cancel(self):
        """Request cancellation before the next spectrum is fitted."""
        self._cancel_requested = True

    def _is_cancelled(self) -> bool:
        return self._cancel_requested

    def _progress(
        self,
        completed: int,
        total: int,
    ):
        self.status_changed.emit(
            f"Fitting spectra: "
            f"{completed} / {total}"
        )

        self.progress_changed.emit(
            completed,
            total,
        )

    @Slot()
    def run(self):
        try:
            result = fit_dataset(
                self.dataset,
                self.model_name,
                self.fit_settings,
                progress_callback=(
                    self._progress
                ),
                cancel_callback=(
                    self._is_cancelled
                ),
            )

            if self._cancel_requested:
                self.cancelled.emit()
            else:
                self.completed.emit(result)

        except Exception as exc:
            self.failed.emit(str(exc))


class MultiPeakFittingWorker(QObject):
    """Fit one or more explicitly selected target peaks in every pixel."""

    progress_changed = Signal(int, int)
    status_changed = Signal(str)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        dataset,
        model_name,
        approved_peak_positions,
        fit_settings=None,
    ):
        super().__init__()

        self.dataset = dataset
        self.model_name = model_name

        self.approved_peak_positions = list(
            approved_peak_positions
        )

        self.fit_settings = (
            fit_settings or {}
        )

        self._cancel_requested = False

    def request_cancel(self):
        """Request cancellation before the next pixel fit."""
        self._cancel_requested = True

    def _is_cancelled(self) -> bool:
        return self._cancel_requested

    def _progress(
        self,
        completed: int,
        total: int,
    ):
        step = max(1, int(total) // 200)

        if completed != total and completed % step:
            return

        self.status_changed.emit(
            f"Fitting target peaks: "
            f"{completed} / {total}"
        )

        self.progress_changed.emit(
            completed,
            total,
        )

    @Slot()
    def run(self):
        try:
            peak_result_maps = (
                fit_dataset_for_peaks(
                    self.dataset,
                    self.model_name,
                    self.approved_peak_positions,
                    self.fit_settings,
                    progress_callback=(
                        self._progress
                    ),
                    cancel_callback=(
                        self._is_cancelled
                    ),
                )
            )

            if self._cancel_requested:
                self.cancelled.emit()
            else:
                self.completed.emit(
                    peak_result_maps
                )

        except Exception as exc:
            self.failed.emit(str(exc))

class CallableWorker(QObject):
    """Run one function off the GUI thread with progress and cancel support.

    The function receives (report, is_cancelled). report(done, total,
    message) updates the progress dialog; is_cancelled() returns True once
    the user has asked to cancel.
    """

    progress_changed = Signal(int, int)
    status_changed = Signal(str)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, function):
        super().__init__()

        self._function = function

        self._cancel_requested = False

    def request_cancel(self):
        """Request cancellation at the next safe point."""
        self._cancel_requested = True

    def is_cancelled(self) -> bool:
        return self._cancel_requested

    def report(
        self,
        completed: int,
        total: int,
        message: str = "",
    ):
        if message:
            self.status_changed.emit(message)

        self.progress_changed.emit(
            int(completed),
            int(total),
        )

    @Slot()
    def run(self):
        try:
            outcome = self._function(
                self.report,
                self.is_cancelled,
            )

            if self._cancel_requested:
                self.cancelled.emit()
            else:
                self.completed.emit(outcome)

        except Exception as exc:
            self.failed.emit(str(exc))