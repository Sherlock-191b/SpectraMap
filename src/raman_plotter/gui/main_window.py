from __future__ import annotations


import numpy as np

from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QHBoxLayout,
    QMainWindow,
    QProgressDialog,
    QSplitter,
    QWidget,
)

from ..analysis.two_d_calibration import (
    calibrate_dataset,
    create_calibrated_fitting_dataset,
)
from ..analysis.two_d_peak_detection import (
    detect_roi_peaks,
)
from ..core.data_models import (
    ApplicationDataset,
)
from ..core.two_d_data_models import (
    SpectralROI,
)
from ..data.data_loader import (
    load_x_axis,
    load_y_data,
    reshape_y_data,
)
from ..data.data_validator import (
    validate_dataset,
)
from ..data.header_parser import (
    parse_header,
)
from .dialogs import (
    show_error_dialog,
)
from .heatmap_window import (
    HeatmapWindow,
)
from .import_panel import ImportPanel
from .initial_preview import (
    InitialPreviewPanel,
)
from .workers import (
    DataLoadingWorker,
    FileDetectionWorker,
    FittingWorker,
    MultiPeakFittingWorker,
)


class MainWindow(QMainWindow):
    """Coordinate import, validation, preview, fitting, and heatmaps."""

    def __init__(
        self,
        parent=None,
    ):
        super().__init__(
            parent
        )

        self.setWindowTitle(
            "2D Spectral Map Plotter"
        )

        self.resize(
            1200,
            750,
        )

        self.current_dataset = None
        self.calibrated_dataset = None
        self.current_validation_report = None
        self.heatmap_window = None

        self.spectral_roi = SpectralROI()
        self.calibration_result = None

        self._threads = []

        self.progress_dialog = None
        self.auto_detection_progress = None

        self._create_ui()


    def _create_ui(self):
        """Create the workflow sidebar and preview."""
        self.import_panel = ImportPanel(
            self
        )

        self.preview_panel = InitialPreviewPanel(
            self
        )

        # Import and validation.
        self.import_panel.auto_detection_requested.connect(
            self.start_auto_detection
        )

        self.import_panel.files_changed.connect(
            self.on_manual_file_changed
        )

        self.import_panel.generate_requested.connect(
            self.on_generate_heatmap_clicked
        )

        # Representative spectrum.
        self.import_panel.representative_mode_changed.connect(
            self.preview_panel.set_representative_mode
        )

        self.preview_panel.representative_mode_changed.connect(
            self.on_representative_mode_changed
        )

        self.preview_panel.pixel_selected.connect(
            self.import_panel.set_selected_pixel_mode
        )

        self.preview_panel.pixel_selected.connect(
            self.on_representative_pixel_selected
        )

        # ROI.
        self.import_panel.roi_values_changed.connect(
            self.on_roi_values_changed
        )

        self.import_panel.roi_show_requested.connect(
            self.on_roi_show_requested
        )

        self.import_panel.roi_undo_requested.connect(
            self.on_roi_undo_requested
        )

        self.preview_panel.roi_changed.connect(
            self.on_preview_roi_changed
        )

        self.preview_panel.roi_cleared.connect(
            self.on_preview_roi_cleared
        )

        # Peak detection.
        self.import_panel.peak_detection_requested.connect(
            self.on_peak_detection_requested
        )

        self.import_panel.peak_clear_requested.connect(
            self.on_peak_clear_requested
        )

        self.import_panel.peak_remove_requested.connect(
            self.on_peak_remove_requested
        )

        self.import_panel.peak_approval_changed.connect(
            self.on_peak_approval_changed
        )

        self.import_panel.peak_manual_add_requested.connect(
            self.on_peak_manual_add_requested
        )

        self.preview_panel.peak_clicked.connect(
            self.on_manual_peak_clicked
        )

        # Calibration.
        self.import_panel.calibration_method_changed.connect(
            self.on_calibration_method_changed
        )

        self.import_panel.known_reference_changed.connect(
            self.on_known_reference_changed
        )

        self.import_panel.known_reference_value_changed.connect(
            self.on_known_reference_value_changed
        )

        self.import_panel.calibration_apply_requested.connect(
            self.on_apply_calibration
        )

        self.import_panel.calibration_clear_requested.connect(
            self.on_clear_calibration
        )

        splitter = QSplitter(
            Qt.Orientation.Horizontal,
            self,
        )

        splitter.setChildrenCollapsible(
            False
        )

        splitter.addWidget(
            self.import_panel
        )

        splitter.addWidget(
            self.preview_panel
        )

        splitter.setStretchFactor(
            0,
            0,
        )

        splitter.setStretchFactor(
            1,
            1,
        )

        splitter.setSizes(
            [
                360,
                840,
            ]
        )

        central = QWidget()

        layout = QHBoxLayout(
            central
        )

        layout.setContentsMargins(
            4,
            4,
            4,
            4,
        )

        layout.addWidget(
            splitter
        )

        self.setCentralWidget(
            central
        )


    # ------------------------------------------------------
    # Progress handling
    # ------------------------------------------------------

    def _close_generation_progress(self):
        """Close fitting progress and restore the import panel."""
        if self.progress_dialog is not None:
            self.progress_dialog.close()
            self.progress_dialog.deleteLater()
            self.progress_dialog = None

        self.import_panel.setEnabled(
            True
        )


    def _close_auto_detection_progress(self):
        """Close auto-detection progress."""
        if self.auto_detection_progress is not None:
            self.auto_detection_progress.close()
            self.auto_detection_progress.deleteLater()
            self.auto_detection_progress = None

        self.import_panel.setEnabled(
            True
        )


    # ------------------------------------------------------
    # Automatic file detection
    # ------------------------------------------------------

    def start_auto_detection(
        self,
        folder_path: str,
    ):
        """Detect the three input files in a background thread."""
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


    def _on_auto_detection_failed(
        self,
        message: str,
    ):
        """Handle automatic file-detection failure."""
        self._close_auto_detection_progress()

        show_error_dialog(
            self,
            "File detection failed",
            message,
        )


    def on_auto_detection_completed(
        self,
        result,
    ):
        """Update file rows from automatic detection."""
        if result.header_path:
            self.import_panel.file_paths[
                "header"
            ] = result.header_path

            self.import_panel.update_file_status(
                "header",
                "Valid",
                str(result.header_path),
            )

        if result.x_path:
            self.import_panel.file_paths[
                "x"
            ] = result.x_path

            self.import_panel.update_file_status(
                "x",
                "Valid",
                str(result.x_path),
            )

        if result.y_path:
            self.import_panel.file_paths[
                "y"
            ] = result.y_path

            self.import_panel.update_file_status(
                "y",
                "Valid",
                str(result.y_path),
            )

        if result.warnings:
            self.import_panel.validation_label.setText(
                "<br>".join(
                    result.warnings
                )
            )

        if all(
            self.import_panel.file_paths.values()
        ):
            self.on_manual_file_changed()


    # ------------------------------------------------------
    # Import and validation
    # ------------------------------------------------------

    def on_manual_file_changed(self):
        """Load selected files and validate their structure."""
        paths = (
            self.import_panel.file_paths
        )

        if not all(
            paths.values()
        ):
            self.import_panel.update_generate_button_state()
            return

        try:
            metadata = parse_header(
                paths["header"]
            )

            x_values = load_x_axis(
                paths["x"]
            )

            y_values = load_y_data(
                paths["y"]
            )

            report = validate_dataset(
                metadata,
                x_values,
                y_values,
            )

            self.on_validation_completed(
                report,
                metadata,
            )

        except Exception as exc:
            self.preview_panel.clear_preview()

            show_error_dialog(
                self,
                "Dataset validation failed",
                str(exc),
            )

            self.import_panel.update_generate_button_state()


    def on_validation_completed(
        self,
        report,
        metadata=None,
    ):
        """Update validation and load valid data into the preview."""
        self.current_validation_report = (
            report
        )

        self.import_panel.update_validation_summary(
            report
        )

        if not report.is_valid:
            self.preview_panel.clear_preview()
            self._reset_workflow_controls()
            return

        if metadata is None:
            self.preview_panel.clear_preview()
            self._reset_workflow_controls()
            return

        try:
            paths = (
                self.import_panel.file_paths
            )

            x_values = load_x_axis(
                paths["x"]
            )

            y_values = load_y_data(
                paths["y"]
            )

            spectra = reshape_y_data(
                y_values,
                metadata,
                ordering="spectrum_per_pixel",
            )

            from ..core.data_models import (
                SpectralDataset,
            )

            self.current_dataset = SpectralDataset(
                metadata=metadata,
                spectral_axis=x_values,
                spectra=spectra,
                x_coordinates=np.tile(
                    np.arange(
                        metadata.size_x,
                        dtype=float,
                    ),
                    (
                        metadata.size_y,
                        1,
                    ),
                ),
                y_coordinates=np.tile(
                    np.arange(
                        metadata.size_y,
                        dtype=float,
                    ).reshape(
                        -1,
                        1,
                    ),
                    (
                        1,
                        metadata.size_x,
                    ),
                ),
                source_files={
                    "header": paths[
                        "header"
                    ],
                    "x": paths["x"],
                    "y": paths["y"],
                },
            )

            self.import_panel.set_header_information(
                metadata
            )

            self.preview_panel.set_dataset(
                metadata=metadata,
                spectral_axis=x_values,
                spectra=spectra,
            )

            self.spectral_roi.clear()
            self.calibration_result = None
            self.calibrated_dataset = None

            x_min = float(
                np.min(x_values)
            )

            x_max = float(
                np.max(x_values)
            )

            self.import_panel.enable_roi_controls(
                x_min,
                x_max,
            )

            self.import_panel.set_roi_limits(
                x_min,
                x_max,
            )

            self.import_panel.enable_peak_detection(
                False
            )

            self.import_panel.enable_calibration_controls(
                False
            )

            self.import_panel.set_workflow_status(
                "Dataset valid. Select and show an ROI."
            )

            self.statusBar().showMessage(
                "Validated dataset loaded into preview."
            )

        except Exception as exc:
            self.preview_panel.clear_preview()

            show_error_dialog(
                self,
                "Preview creation failed",
                str(exc),
            )

            self.statusBar().showMessage(
                "Preview creation failed."
            )


    def _reset_workflow_controls(self):
        """Reset dependent controls after invalid or cleared data."""
        self.spectral_roi.clear()
        self.calibration_result = None
        self.calibrated_dataset = None

        self.import_panel.disable_roi_controls()

        self.import_panel.enable_peak_detection(
            False
        )

        self.import_panel.set_detected_peaks(
            []
        )

        self.import_panel.set_reference_peak_candidates(
            []
        )

        self.import_panel.enable_calibration_controls(
            False
        )


    # ------------------------------------------------------
    # Representative spectrum
    # ------------------------------------------------------

    def on_representative_mode_changed(
        self,
        mode: str,
    ):
        """Report the active representative-spectrum source."""
        labels = {
            "mean": "Mean spectrum",
            "median": "Median spectrum",
            "selected_pixel": "Selected pixel",
        }

        self.statusBar().showMessage(
            "Representative source: "
            f"{labels.get(mode, mode)}"
        )


    def on_representative_pixel_selected(
        self,
        row: int,
        column: int,
    ):
        """Report the selected representative pixel."""
        self.statusBar().showMessage(
            "Representative pixel selected: "
            f"row {row}, column {column}"
        )


    def _get_representative_spectrum(self):
        """Return the active representative X/Y spectrum."""
        preview = self.preview_panel

        if (
            preview.current_spectral_axis is None
            or preview.current_spectra is None
        ):
            raise ValueError(
                "Load a valid dataset first."
            )

        x_values = (
            preview.current_spectral_axis
        )

        spectra = (
            preview.current_spectra
        )

        mode = (
            preview.representative_mode
        )

        if mode == "mean":
            y_values = np.nanmean(
                spectra,
                axis=(0, 1),
            )

        elif mode == "selected_pixel":
            if preview.selected_pixel is None:
                raise ValueError(
                    "Select a representative pixel."
                )

            row, column = (
                preview.selected_pixel
            )

            y_values = spectra[
                row,
                column,
                :,
            ]

        else:
            y_values = np.nanmedian(
                spectra,
                axis=(0, 1),
            )

        return (
            np.asarray(x_values),
            np.asarray(y_values),
        )


    def _get_current_roi_spectrum(self):
        """Return the representative spectrum inside the ROI."""
        x_values, y_values = (
            self._get_representative_spectrum()
        )

        bounds = (
            self.spectral_roi.normalized_bounds()
        )

        if bounds is None:
            raise ValueError(
                "Select and show an ROI first."
            )

        start, end = bounds

        mask = (
            (x_values >= start)
            & (x_values <= end)
        )

        if int(
            np.count_nonzero(mask)
        ) < 3:
            raise ValueError(
                "The ROI must contain at least "
                "three spectral points."
            )

        return (
            x_values[mask],
            y_values[mask],
        )


    # ------------------------------------------------------
    # ROI callbacks
    # ------------------------------------------------------

    def on_roi_values_changed(
        self,
        start: float,
        end: float,
    ):
        """Update ROI values only; preview updates on Show ROI."""
        self.preview_panel.set_pending_roi(
            start,
            end,
        )

        self.preview_panel.set_detected_peaks(
            []
        )

        self.import_panel.set_detected_peaks(
            []
        )

        self.import_panel.set_reference_peak_candidates(
            []
        )

        self.import_panel.enable_calibration_controls(
            False
        )

        self.calibration_result = None
        self.calibrated_dataset = None

        self.statusBar().showMessage(
            "ROI values changed; click Show ROI to apply."
        )


    def on_roi_show_requested(
        self,
        start: float,
        end: float,
    ):
        """Apply and store the selected ROI."""
        self.spectral_roi.start = float(
            start
        )

        self.spectral_roi.end = float(
            end
        )

        self.spectral_roi.active = True

        self.preview_panel.set_roi(
            start,
            end,
            emit_signal=False,
        )

        self.import_panel.set_roi_limits(
            start,
            end,
        )

        self.import_panel.enable_peak_detection(
            True
        )

        self.preview_panel.set_detected_peaks(
            []
        )

        self.import_panel.set_detected_peaks(
            []
        )

        self.import_panel.set_reference_peak_candidates(
            []
        )

        self.import_panel.enable_calibration_controls(
            False
        )

        self.calibration_result = None
        self.calibrated_dataset = None

        self.import_panel.set_workflow_status(
            "ROI active. Adjust detection settings and detect peaks."
        )

        self.statusBar().showMessage(
            f"ROI displayed: "
            f"{start:.6g} to {end:.6g}"
        )


    def on_roi_undo_requested(self):
        """Clear the ROI and dependent peak/calibration state."""
        self.spectral_roi.clear()
        self.calibration_result = None

        self.preview_panel.clear_roi()

        self.preview_panel.set_detected_peaks(
            []
        )

        self.import_panel.set_detected_peaks(
            []
        )

        self.import_panel.set_reference_peak_candidates(
            []
        )

        self.import_panel.enable_peak_detection(
            False
        )

        self.import_panel.enable_calibration_controls(
            False
        )

        self.statusBar().showMessage(
            "ROI cleared."
        )


    def on_preview_roi_changed(
        self,
        start: float,
        end: float,
    ):
        """Synchronize state after plot-boundary dragging."""
        self.spectral_roi.start = float(
            start
        )

        self.spectral_roi.end = float(
            end
        )

        self.spectral_roi.active = True

        self.import_panel.set_roi_limits(
            start,
            end,
        )

        self.preview_panel.set_detected_peaks(
            []
        )

        self.import_panel.set_detected_peaks(
            []
        )

        self.import_panel.set_reference_peak_candidates(
            []
        )

        self.import_panel.enable_calibration_controls(
            False
        )

        self.calibration_result = None
        self.calibrated_dataset = None

        if self.current_dataset is not None:
            x_values = (
                self.current_dataset.spectral_axis
            )

            roi_points = int(
                (
                    (x_values >= start)
                    & (x_values <= end)
                ).sum()
            )

            if (
                roi_points >= 3
                and abs(end - start) > 0
            ):
                self.import_panel.enable_peak_detection(
                    True
                )

                self.import_panel.set_workflow_status(
                    "ROI active. Adjust detection settings and detect peaks."
                )

            else:
                self.import_panel.enable_peak_detection(
                    False
                )

        self.statusBar().showMessage(
            "ROI changed; detected peaks cleared."
        )


    def on_preview_roi_cleared(self):
        """Synchronize state after the preview clears its ROI."""
        self.spectral_roi.clear()
        self.calibration_result = None
        self.calibrated_dataset = None

        self.preview_panel.set_detected_peaks(
            []
        )

        self.import_panel.set_detected_peaks(
            []
        )

        self.import_panel.set_reference_peak_candidates(
            []
        )

        self.import_panel.enable_peak_detection(
            False
        )

        self.import_panel.enable_calibration_controls(
            False
        )


    # ------------------------------------------------------
    # Peak detection and editing
    # ------------------------------------------------------

    def on_peak_detection_requested(
        self,
        settings: dict,
    ):
        """Detect editable peaks in the representative ROI."""
        try:
            x_roi, y_roi = (
                self._get_current_roi_spectrum()
            )

            y_min = float(
                np.min(y_roi)
            )

            y_max = float(
                np.max(y_roi)
            )

            y_range = max(
                y_max - y_min,
                np.finfo(float).eps,
            )

            minimum_prominence = (
                settings[
                    "prominence_fraction"
                ]
                * y_range
            )

            peaks = detect_roi_peaks(
                x_roi,
                y_roi,
                minimum_prominence=(
                    minimum_prominence
                ),
                minimum_distance_points=(
                    settings[
                        "minimum_distance_points"
                    ]
                ),
                minimum_width_points=(
                    settings[
                        "minimum_width_points"
                    ]
                ),
            )

            for peak in peaks:
                peak.raw_x_position = float(
                    peak.x_position
                )

            self.preview_panel.set_detected_peaks(
                peaks
            )

            self.import_panel.set_detected_peaks(
                peaks
            )

            self.import_panel.set_reference_peak_candidates(
                peaks
            )

            self.import_panel.enable_calibration_controls(
                any(
                    peak.approved
                    for peak in peaks
                )
            )

            self.import_panel.set_workflow_status(
                "Peaks detected. Approve the peaks needed for tracking."
            )

            self.statusBar().showMessage(
                f"Detected {len(peaks)} ROI peak(s)."
            )

        except Exception as exc:
            show_error_dialog(
                self,
                "Peak detection failed",
                str(exc),
            )


    def on_peak_clear_requested(self):
        """Clear detected peaks and calibration candidates."""
        self.preview_panel.clear_detected_peaks()

        self.import_panel.set_detected_peaks(
            []
        )

        self.import_panel.set_reference_peak_candidates(
            []
        )

        self.import_panel.enable_calibration_controls(
            False
        )

        self.calibration_result = None
        self.calibrated_dataset = None

        self.statusBar().showMessage(
            "Detected peaks and calibration cleared."
        )


    def on_peak_remove_requested(
        self,
        peak_id: int,
    ):
        """Remove one representative peak candidate."""
        peaks = list(
            self.preview_panel.detected_peaks
        )

        remaining = [
            peak
            for peak in peaks
            if peak.peak_id != peak_id
        ]

        remaining.sort(
            key=lambda peak: peak.x_position
        )

        for number, peak in enumerate(
            remaining,
            start=1,
        ):
            peak.peak_id = number

        self.preview_panel.set_detected_peaks(
            remaining
        )

        self.import_panel.set_detected_peaks(
            remaining
        )

        self.import_panel.set_reference_peak_candidates(
            remaining
        )

        has_approved = any(
            peak.approved
            for peak in remaining
        )

        self.import_panel.enable_calibration_controls(
            has_approved
        )

        self.calibration_result = None
        self.calibrated_dataset = None

        self.statusBar().showMessage(
            f"Removed Peak {peak_id}."
        )


    def on_peak_approval_changed(
        self,
        peak_id: int,
        approved: bool,
    ):
        """Update peak approval and calibration candidates."""
        for peak in (
            self.preview_panel.detected_peaks
        ):
            if peak.peak_id == peak_id:
                peak.approved = approved
                break

        peaks = list(
            self.preview_panel.detected_peaks
        )

        self.preview_panel.update_representative_spectrum()

        self.import_panel.set_reference_peak_candidates(
            peaks
        )

        has_approved = any(
            peak.approved
            for peak in peaks
        )

        self.import_panel.enable_calibration_controls(
            has_approved
        )

        self.calibration_result = None
        self.calibrated_dataset = None

        if has_approved:
            self.import_panel.set_workflow_status(
                "Approved peak available. Configure calibration."
            )

        self.statusBar().showMessage(
            f"Peak {peak_id} "
            f"{'approved' if approved else 'excluded'}."
        )


    def on_peak_manual_add_requested(self):
        """Enable click-to-add mode on the preview spectrum."""
        self.preview_panel.start_manual_peak_selection()

        self.statusBar().showMessage(
            "Click the representative spectrum "
            "to add a peak."
        )


    def on_manual_peak_clicked(
        self,
        x_position: float,
    ):
        """Add a manually selected representative peak."""
        x_values, y_values = (
            self._get_representative_spectrum()
        )

        index = int(
            np.argmin(
                np.abs(
                    x_values - x_position
                )
            )
        )

        from ..core.two_d_data_models import (
            SpectralPeakCandidate,
        )

        candidate = SpectralPeakCandidate(
            peak_id=(
                len(
                    self.preview_panel.detected_peaks
                )
                + 1
            ),
            index=index,
            x_position=float(
                x_values[index]
            ),
            y_position=float(
                y_values[index]
            ),
            prominence=None,
            estimated_fwhm=None,
            approved=True,
            manually_added=True,
        )

        candidate.raw_x_position = float(
            candidate.x_position
        )

        peaks = list(
            self.preview_panel.detected_peaks
        )

        peaks.append(
            candidate
        )

        peaks.sort(
            key=lambda peak: peak.x_position
        )

        for number, peak in enumerate(
            peaks,
            start=1,
        ):
            peak.peak_id = number

        self.preview_panel.set_detected_peaks(
            peaks
        )

        self.import_panel.set_detected_peaks(
            peaks
        )

        self.import_panel.set_reference_peak_candidates(
            peaks
        )

        self.import_panel.enable_calibration_controls(
            True
        )

        self.calibration_result = None
        self.calibrated_dataset = None

        self.statusBar().showMessage(
            "Added manual peak at "
            f"{candidate.x_position:.6g}."
        )


    # ------------------------------------------------------
    # Calibration
    # ------------------------------------------------------

    def on_calibration_method_changed(
        self,
        method: str,
    ):
        """Report the selected calibration method."""
        self.statusBar().showMessage(
            f"Calibration method: {method}"
        )


    def on_known_reference_changed(
        self,
        peak_id: int,
    ):
        """Report the selected reference peak."""
        self.statusBar().showMessage(
            f"Reference candidate: Peak {peak_id}"
        )


    def on_known_reference_value_changed(
        self,
        value: float,
    ):
        """Report the theoretical reference position."""
        self.statusBar().showMessage(
            "Known reference position: "
            f"{value:.6g}"
        )


    def on_apply_calibration(self):
        """Apply calibration independently to every pixel."""
        if self.current_dataset is None:
            show_error_dialog(
                self,
                "Calibration unavailable",
                "Load a complete dataset first.",
            )
            return

        method = (
            self.import_panel
            .get_selected_calibration_method()
        )

        reference_peak = None
        known_position = None

        if method == "Known reference peak":
            peak_id = (
                self.import_panel
                .get_selected_reference_peak_id()
            )

            if peak_id is None:
                show_error_dialog(
                    self,
                    "Reference peak required",
                    "Select a detected reference peak.",
                )
                return

            for peak in (
                self.preview_panel.detected_peaks
            ):
                if peak.peak_id == peak_id:
                    reference_peak = peak
                    break

            if reference_peak is None:
                show_error_dialog(
                    self,
                    "Reference peak unavailable",
                    "The selected peak no longer exists.",
                )
                return

            known_position = (
                self.import_panel
                .get_known_reference_position()
            )

        try:
            self.calibration_result = calibrate_dataset(
                self.current_dataset,
                method=method,
                reference_peak=reference_peak,
                known_reference_position=known_position,
            )

            valid_count = int(
                np.count_nonzero(
                    self.calibration_result.status
                    == "valid"
                )
            )

            total_count = (
                self.current_dataset.metadata.pixel_count
            )

            if valid_count == 0:
                raise ValueError(
                    "Calibration did not produce any valid pixels."
                )

            self.calibrated_dataset = (
                create_calibrated_fitting_dataset(
                    self.current_dataset,
                    self.calibration_result,
                )
            )

            selected_reference_peak_id = None

            if method == "Known reference peak":
                selected_reference_peak_id = (
                    self.import_panel
                    .get_selected_reference_peak_id()
                )

            self.preview_panel.apply_axis_calibration(
                self.calibration_result,
                selected_reference_peak_id=selected_reference_peak_id,
                known_reference_position=known_position,
            )

            self.import_panel.set_detected_peaks(
                self.preview_panel.detected_peaks
            )

            self.import_panel.set_workflow_status(
                "Calibration complete. Peak positions updated to calibrated axis."
            )

            self.statusBar().showMessage(
                "Calibration applied to the full dataset: "
                f"{valid_count}/{total_count} pixels valid. "
                "Preview and peak positions updated."
            )

        except Exception as exc:
            show_error_dialog(
                self,
                "Calibration failed",
                str(exc),
            )


    def on_clear_calibration(self):
        """Clear the current per-pixel calibration."""
        self.calibration_result = None
        self.calibrated_dataset = None

        self.preview_panel.undo_axis_calibration()

        self.import_panel.set_detected_peaks(
            self.preview_panel.detected_peaks
        )

        self.import_panel.set_workflow_status(
            "Calibration cleared. Peak positions restored to raw axis."
        )

        self.statusBar().showMessage(
            "Calibration cleared; preview and peak positions restored to raw axis."
        )


    # ------------------------------------------------------
    # Heatmap generation and fitting
    # ------------------------------------------------------

    def on_generate_heatmap_clicked(self):
        """Load the complete dataset and start fitting."""
        paths = (
            self.import_panel.file_paths
        )

        if not all(
            paths.values()
        ):
            return

        self.import_panel.setEnabled(
            False
        )

        self.progress_dialog = QProgressDialog(
            "Preparing fit...",
            "Cancel",
            0,
            100,
            self,
        )

        self.progress_dialog.setWindowTitle(
            "Generating heat map"
        )

        self.progress_dialog.setAutoClose(
            False
        )

        self.progress_dialog.show()

        self._load_thread = QThread(
            self
        )

        self._load_worker = DataLoadingWorker(
            paths["header"],
            paths["x"],
            paths["y"],
        )

        self._load_worker.moveToThread(
            self._load_thread
        )

        self._load_thread.started.connect(
            self._load_worker.run
        )

        self._load_worker.completed.connect(
            self._start_fitting
        )

        self._load_worker.failed.connect(
            self._on_data_loading_failed
        )

        self._load_worker.completed.connect(
            self._load_thread.quit
        )

        self._load_worker.failed.connect(
            self._load_thread.quit
        )

        self._load_thread.finished.connect(
            self._load_worker.deleteLater
        )

        self._load_thread.finished.connect(
            self._load_thread.deleteLater
        )

        self._threads.append(
            self._load_thread
        )

        self._load_thread.start()


    def _on_data_loading_failed(
        self,
        message: str,
    ):
        """Handle complete-data loading failure."""
        self._close_generation_progress()

        show_error_dialog(
            self,
            "Data loading failed",
            message,
        )


    def _get_approved_peak_positions(self):
        """Return calibrated positions of all approved representative peaks."""
        approved_peaks = [
            peak
            for peak in self.preview_panel.detected_peaks
            if peak.approved
        ]

        approved_peaks.sort(
            key=lambda peak: peak.x_position
        )

        return [
            float(peak.x_position)
            for peak in approved_peaks
        ]


    def _get_active_roi_bounds(self):
        """Return the displayed Window 1 ROI bounds for fitting and Window 3."""
        bounds = self.spectral_roi.normalized_bounds()

        if bounds is None:
            raise ValueError(
                "Select and show an ROI before generating a heat map."
            )

        roi_minimum, roi_maximum = bounds

        if not (
            np.isfinite(roi_minimum)
            and np.isfinite(roi_maximum)
        ):
            raise ValueError(
                "The selected ROI bounds are invalid."
            )

        if roi_minimum >= roi_maximum:
            raise ValueError(
                "The selected ROI must have a non-zero width."
            )

        return (
            float(roi_minimum),
            float(roi_maximum),
        )


    def _build_fit_settings(self):
        """Build fitting settings, including ROI-wide curve storage."""
        roi_minimum, roi_maximum = (
            self._get_active_roi_bounds()
        )

        return {
            "baseline_type": (
                self.import_panel
                .get_selected_baseline_type()
            ),
            "local_window_multiplier": 3.0,
            "minimum_r_squared": 0.85,
            "minimum_peak_prominence_ratio": 0.05,
            "minimum_peak_width_points": 1.5,
            "minimum_local_fit_points": 9,

            # Required for Window 3:
            # Store one selected-peak fitted curve per pixel
            # across the complete Window 1 ROI.
            "store_fitted_curves": True,
            "return_fitted_curve": True,
            "roi_minimum": roi_minimum,
            "roi_maximum": roi_maximum,
        }


    def _start_fitting(
        self,
        dataset,
    ):
        """Start single-peak or multi-peak fitting in a background thread."""
        self.current_dataset = dataset

        dataset_for_fitting = (
            self.calibrated_dataset
            if self.calibrated_dataset is not None
            else dataset
        )

        try:
            approved_peak_positions = (
                self._get_approved_peak_positions()
            )

            fit_settings = (
                self._build_fit_settings()
            )

        except ValueError as exc:
            self._close_generation_progress()

            show_error_dialog(
                self,
                "Heat-map generation unavailable",
                str(exc),
            )

            return

        self._fit_thread = QThread(
            self
        )

        if len(
            approved_peak_positions
        ) > 1:
            self._fit_worker = MultiPeakFittingWorker(
                dataset_for_fitting,
                self.import_panel.get_selected_fit_model(),
                approved_peak_positions,
                fit_settings,
            )

        else:
            self._fit_worker = FittingWorker(
                dataset_for_fitting,
                self.import_panel.get_selected_fit_model(),
                fit_settings,
            )

        self._fit_worker.moveToThread(
            self._fit_thread
        )

        self._fit_thread.started.connect(
            self._fit_worker.run
        )

        self._fit_worker.progress_changed.connect(
            self.on_fit_progress_changed
        )

        self._fit_worker.status_changed.connect(
            self.progress_dialog.setLabelText
        )

        self._fit_worker.completed.connect(
            self.on_fit_completed
        )

        self._fit_worker.failed.connect(
            self._on_fitting_failed
        )

        self._fit_worker.cancelled.connect(
            self.on_fit_cancelled
        )

        self._fit_worker.completed.connect(
            self._fit_thread.quit
        )

        self._fit_worker.failed.connect(
            self._fit_thread.quit
        )

        self._fit_worker.cancelled.connect(
            self._fit_thread.quit
        )

        self._fit_thread.finished.connect(
            self._fit_worker.deleteLater
        )

        self._fit_thread.finished.connect(
            self._fit_thread.deleteLater
        )

        self.progress_dialog.canceled.connect(
            self._fit_worker.request_cancel
        )

        self._threads.append(
            self._fit_thread
        )

        self._fit_thread.start()


    def on_fit_progress_changed(
        self,
        completed: int,
        total: int,
    ):
        """Update fitting progress."""
        if (
            self.progress_dialog is None
            or not total
        ):
            return

        self.progress_dialog.setMaximum(
            total
        )

        self.progress_dialog.setValue(
            completed
        )


    def _on_fitting_failed(
        self,
        message: str,
    ):
        """Handle fitting failure."""
        self._close_generation_progress()

        show_error_dialog(
            self,
            "Fitting failed",
            message,
        )


    def on_fit_completed(
        self,
        fit_result,
    ):
        """Create the application dataset and open heatmap."""
        self._close_generation_progress()

        approved_peak_positions = (
            self._get_approved_peak_positions()
        )

        if len(
            approved_peak_positions
        ) > 1:
            peak_result_maps = fit_result

            if not peak_result_maps:
                show_error_dialog(
                    self,
                    "No fitting results",
                    "The multi-peak fitting process returned no result maps.",
                )
                return

            primary_fit_result_map = (
                peak_result_maps[0]
            )

            peak_labels = [
                f"Peak {peak_index + 1}"
                for peak_index in range(
                    len(peak_result_maps)
                )
            ]

        else:
            peak_result_maps = []

            primary_fit_result_map = (
                fit_result
            )

            peak_labels = []

        valid_count = int(
            np.count_nonzero(
                primary_fit_result_map.fit_status
                == "valid"
            )
        )

        if valid_count == 0:
            show_error_dialog(
                self,
                "No valid fitted peaks",
                "No pixel produced a valid fit.",
            )
            return

        try:
            fit_settings = (
                self._build_fit_settings()
            )

        except ValueError:
            # A completed fit already exists. Preserve its results
            # even if a user changes the Window 1 ROI while it runs.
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
                "store_fitted_curves": True,
                "return_fitted_curve": True,
            }

        application_dataset = ApplicationDataset(
            spectral_dataset=self.current_dataset,
            fit_result_map=primary_fit_result_map,
            fit_model_name=(
                self.import_panel
                .get_selected_fit_model()
            ),
            fit_settings=fit_settings,
            source_files=self.current_dataset.source_files,
            is_calibrated=(
                self.calibrated_dataset is not None
            ),
            calibrated_dataset=self.calibrated_dataset,
            peak_result_maps=peak_result_maps,
            peak_labels=peak_labels,
        )

        self.heatmap_window = HeatmapWindow(
            application_dataset,
            self,
        )

        if peak_result_maps:
            self.heatmap_window.controls.set_available_peaks(
                len(peak_result_maps)
            )

        self.heatmap_window.show()


    def on_fit_cancelled(self):
        """Restore Window 1 after cancellation."""
        self._close_generation_progress()

        self.import_panel.update_generate_button_state()