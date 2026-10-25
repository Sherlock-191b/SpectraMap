from PySide6.QtCore import QObject, Signal, Slot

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