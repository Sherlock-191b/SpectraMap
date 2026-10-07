
from pathlib import Path

import numpy as np

from PySide6.QtCore import (
    Qt,
    QThread,
)
from PySide6.QtWidgets import QHBoxLayout, QMainWindow, QProgressDialog, QSplitter, QWidget

from ..analysis.fit_worker import fit_dataset
from ..core.data_models import ApplicationDataset
from ..data.data_loader import load_complete_dataset, load_x_axis, load_y_data
from ..data.data_validator import validate_dataset
from ..data.header_parser import parse_header
from .dialogs import show_detection_override_dialog, show_error_dialog
from .heatmap_window import HeatmapWindow
from .import_panel import ImportPanel
from .initial_preview import InitialPreviewPanel
from .workers import DataLoadingWorker, FileDetectionWorker, FittingWorker


class MainWindow(QMainWindow):
    """Coordinate Window 1's import, validation, fitting, and preview workflow."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("2D Spectral Map Plotter")
        self.resize(1200, 750)
        self.current_dataset = None
        self.current_validation_report = None
        self.heatmap_window = None
        self._threads = []
        self._create_ui()

    def _create_ui(self):
        self.import_panel = ImportPanel(self)
        self.preview_panel = InitialPreviewPanel(self)
        self.import_panel.auto_detection_requested.connect(self.start_auto_detection)
        self.import_panel.files_changed.connect(self.on_manual_file_changed)
        self.import_panel.generate_requested.connect(self.on_generate_heatmap_clicked)
        splitter = QSplitter()
        splitter.addWidget(self.import_panel)
        splitter.addWidget(self.preview_panel)
        splitter.setStretchFactor(1, 1)
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(splitter)
        self.setCentralWidget(central)
    
    def _close_generation_progress(
        self,
    ):
        """Close heatmap-generation feedback and restore import controls."""
        if getattr(
            self,
            "progress_dialog",
            None,
        ) is not None:
            self.progress_dialog.close()
            self.progress_dialog.deleteLater()
            self.progress_dialog = None

        self.import_panel.setEnabled(
            True
        )

    def _close_auto_detection_progress(
        self,
    ):
        """Close auto-upload feedback and restore import controls."""
        if getattr(
            self,
            "auto_detection_progress",
            None,
        ) is not None:
            self.auto_detection_progress.close()
            self.auto_detection_progress.deleteLater()
            self.auto_detection_progress = None

        self.import_panel.setEnabled(
            True
        )


    def _on_auto_detection_failed(
        self,
        message: str,
    ):
        """Display auto-upload failure and restore the import panel."""
        self._close_auto_detection_progress()

        show_error_dialog(
            self,
            "File detection failed",
            message,
        )
    
    def start_auto_detection(
        self,
        folder_path: str,
    ):
        """Start content-based detection for a selected folder."""
        self.import_panel.setEnabled(
            False
        )

        self.auto_detection_progress = QProgressDialog(
            "Uploading data from folder...",
            "",
            0,
            0,
            self,
        )

        self.auto_detection_progress.setWindowTitle(
            "Auto Upload"
        )

        self.auto_detection_progress.setWindowModality(
            Qt.WindowModality.WindowModal
        )

        self.auto_detection_progress.setCancelButton(
            None
        )

        self.auto_detection_progress.setMinimumDuration(
            0
        )

        self.auto_detection_progress.setAutoClose(
            False
        )

        self.auto_detection_progress.setAutoReset(
            False
        )

        self.auto_detection_progress.show()

        self._detection_thread = QThread(
            self
        )

        self._detection_worker = FileDetectionWorker(
            folder_path
        )

        self._detection_worker.moveToThread(
            self._detection_thread
        )

        self._detection_thread.started.connect(
            self._detection_worker.run
        )

        self._detection_worker.completed.connect(
            self.on_auto_detection_completed
        )

        self._detection_worker.completed.connect(
            self._close_auto_detection_progress
        )

        self._detection_worker.failed.connect(
            self._on_auto_detection_failed
        )

        self._detection_worker.completed.connect(
            self._detection_thread.quit
        )

        self._detection_worker.failed.connect(
            self._detection_thread.quit
        )

        self._detection_thread.finished.connect(
            self._detection_worker.deleteLater
        )

        self._detection_thread.finished.connect(
            self._detection_thread.deleteLater
        )

        self._threads.append(
            self._detection_thread
        )

        self._detection_thread.start()

    def on_auto_detection_completed(self, result):
        """Update file rows from detection and start dataset validation."""
        if result.header_path:
            self.import_panel.file_paths["header"] = result.header_path
            self.import_panel.update_file_status("header", "Valid", str(result.header_path))
        if result.x_path:
            self.import_panel.file_paths["x"] = result.x_path
            self.import_panel.update_file_status("x", "Valid", str(result.x_path))
        if result.y_path:
            self.import_panel.file_paths["y"] = result.y_path
            self.import_panel.update_file_status("y", "Valid", str(result.y_path))
        if result.warnings:
            self.import_panel.validation_label.setText("<br>".join(result.warnings))
        if all(self.import_panel.file_paths.values()):
            self.on_manual_file_changed()

    def on_manual_file_changed(self):
        """Load selected files and update validation and initial preview."""
        paths = self.import_panel.file_paths
        if not all(paths.values()):
            self.import_panel.update_generate_button_state()
            return
        try:
            metadata = parse_header(paths["header"])
            x_values = load_x_axis(paths["x"])
            y_values = load_y_data(paths["y"])
            report = validate_dataset(metadata, x_values, y_values)
            self.on_validation_completed(report, metadata)
        except Exception as exc:
            show_error_dialog(self, "Dataset validation failed", str(exc))
            self.import_panel.update_generate_button_state()

    def on_validation_completed(self, report, metadata=None):
        """Update validation summary, metadata preview, and Generate state."""
        self.current_validation_report = report
        self.import_panel.update_validation_summary(report)
        if metadata is not None:
            self.preview_panel.show_header_information(metadata)
            self.preview_panel.show_representative_grid(metadata)
    
    def _on_data_loading_failed(
        self,
        message: str,
    ):
        """Handle background dataset-loading failure."""
        self._close_generation_progress()

        show_error_dialog(
            self,
            "Data loading failed",
            message,
        )

    def on_generate_heatmap_clicked(self):
        """Load the complete dataset and start fitting all spectra."""
        paths = self.import_panel.file_paths
        if not all(paths.values()):
            return

        self.import_panel.setEnabled(
            False
        )

        self.progress_dialog = QProgressDialog("Preparing fit...", "Cancel", 0, 100, self)
        self.progress_dialog.setWindowTitle("Generating heat map")
        self.progress_dialog.setAutoClose(False)
        self.progress_dialog.show()
        self._load_thread = QThread(self)
        self._load_worker = DataLoadingWorker(paths["header"], paths["x"], paths["y"])
        self._load_worker.moveToThread(self._load_thread)
        self._load_thread.started.connect(self._load_worker.run)
        self._load_worker.completed.connect(self._start_fitting)
        self._load_worker.failed.connect(
            self._on_data_loading_failed
        )
        self._load_worker.completed.connect(self._load_thread.quit)
        self._load_worker.failed.connect(self._load_thread.quit)
        self._load_thread.finished.connect(self._load_worker.deleteLater)
        self._load_thread.finished.connect(self._load_thread.deleteLater)
        self._threads.append(self._load_thread)
        self._load_thread.start()
    def _on_fitting_failed(
        self,
        message: str,
    ):
        """Handle background fitting failure."""
        self._close_generation_progress()

        show_error_dialog(
            self,
            "Fitting failed",
            message,
        )

    def _start_fitting(self, dataset):
        self.current_dataset = dataset
        self._fit_thread = QThread(self)
        fit_settings = {
            "baseline_type": (
                self.import_panel
                .get_selected_baseline_type()
            ),
            "local_window_multiplier": 3.0,
            "minimum_r_squared": 0.85,
            "minimum_peak_prominence_ratio": 0.05,
            "minimum_peak_width_points": 1.5,
            "minimum_local_fit_points": 9,
        }

        self._fit_worker = FittingWorker(
            dataset,
            self.import_panel.get_selected_fit_model(),
            fit_settings,
        )
        self._fit_worker.moveToThread(self._fit_thread)
        self._fit_thread.started.connect(self._fit_worker.run)
        self._fit_worker.progress_changed.connect(self.on_fit_progress_changed)
        self._fit_worker.status_changed.connect(self.progress_dialog.setLabelText)
        self._fit_worker.completed.connect(self.on_fit_completed)
        self._fit_worker.failed.connect(
            self._on_fitting_failed
        )
        self._fit_worker.cancelled.connect(self.on_fit_cancelled)
        self._fit_worker.completed.connect(self._fit_thread.quit)
        self._fit_worker.failed.connect(self._fit_thread.quit)
        self._fit_worker.cancelled.connect(self._fit_thread.quit)
        self._fit_thread.finished.connect(self._fit_worker.deleteLater)
        self._fit_thread.finished.connect(self._fit_thread.deleteLater)
        self.progress_dialog.canceled.connect(self._fit_worker.request_cancel)
        self._threads.append(self._fit_thread)
        self._fit_thread.start()

    def on_fit_progress_changed(self, completed: int, total: int):
        """Update the fitting progress dialog."""
        if total:
            self.progress_dialog.setMaximum(total)
            self.progress_dialog.setValue(completed)

    def on_fit_completed(self, fit_result_map):
        """Create ApplicationDataset and open Window 2."""
        self._close_generation_progress()

        valid_count = int(
            np.count_nonzero(
                fit_result_map.fit_status == "valid"
            )
        )

        if valid_count == 0:
            show_error_dialog(
                self,
                "No valid fitted peaks",
                (
                    "No pixel produced a valid fit.\n\n"
                    "Check the terminal output for "
                    "FIT STATUS SUMMARY and "
                    "CENTER PIXEL FIT REPORT."
                ),
            )

            return

        fit_settings = {
            "baseline_type": (
                self.import_panel
                .get_selected_baseline_type()
            ),
            "local_window_multiplier": 3.0,
            "minimum_r_squared": 0.00,
            "minimum_peak_prominence_ratio": 0.05,
            "minimum_peak_width_points": 1.5,
            "minimum_local_fit_points": 9,
            "store_fitted_curves": False,
        }

        dataset = ApplicationDataset(
            spectral_dataset=self.current_dataset,
            fit_result_map=fit_result_map,
            fit_model_name=self.import_panel.get_selected_fit_model(),
            fit_settings=fit_settings,
            source_files=self.current_dataset.source_files,
        )
        self.heatmap_window = HeatmapWindow(dataset, self)
        self.heatmap_window.show()

    def on_fit_cancelled(self):
        """Restore Window 1 after fitting cancellation."""
        self._close_generation_progress()

        self.import_panel.update_generate_button_state()