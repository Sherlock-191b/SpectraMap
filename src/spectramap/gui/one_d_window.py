from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QFileDialog,
    QInputDialog,
    QMessageBox,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .app_theme import (
    apply_normal_spinbox_cursors,
)

from ..analysis.one_d_baseline import (
    calculate_baseline,
)

from ..analysis.one_d_peak_detection import (
    detect_peaks,
)

from ..analysis.one_d_peak_fitting import (
    automatic_seed_parameters,
    fit_multiple_peaks,
)

from ..analysis.one_d_roi import (
    normalize_roi,
)
from ..core.one_d_data_models import (
    OneDAnalysisState,
    OneDDataset,
)
from ..core.one_d_history import (
    OneDHistoryManager,
)
from ..core.constants import DUPLICATE_X_AVERAGE, DUPLICATE_X_ERROR
from ..core.errors import DuplicateXError
from ..data.one_d_paste import create_one_d_dataset_from_values
from .paste_data_dialog import PasteDataDialog
from ..data.one_d_loader import (
    create_one_d_dataset,
    create_one_d_dataset_from_arrays,
    get_column_names,
    load_table,
)
from ..export.one_d_csv_exporter import (
    export_one_d_csv,
    export_detected_peaks_csv,
)
from ..export.image_exporter import (
    export_figure,
)
from .dialogs import show_error_dialog
from .one_d_controls import OneDControls
from .one_d_fit_window import OneDFitWindow
from .one_d_deconvolution_window import (
    OneDDeconvolutionWindow,
)
from .one_d_history_panel import (
    OneDHistoryPanel,
)
from .one_d_plot_canvas import OneDPlotCanvas
from .plot_tools import PlotToolbar, build_plot_panel


class OneDWindow(QMainWindow):
    """Provide the main workbench for generic 1D X-Y analysis."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.current_dataset: OneDDataset | None = None

        self.analysis_state: (
            OneDAnalysisState | None
        ) = None

        self.history_manager = OneDHistoryManager()

        self.fit_results_window = None

        self.deconvolution_window = None

        self.setWindowTitle(
            "1D Plotter"
        )

        self.resize(
            1280,
            820,
        )

        self._create_ui()

        self._connect_signals()

        self.set_status_message(
            "Ready to import X-Y data."
        )

    def _create_ui(self):
        """Create scrollable controls, dominant plot, and compact history."""
        central = QWidget(
            self
        )

        layout = QVBoxLayout(
            central
        )

        layout.setContentsMargins(
            6,
            6,
            6,
            6,
        )

        layout.setSpacing(
            6
        )

        self.controls = OneDControls(
            self
        )

        self.canvas = OneDPlotCanvas(
            self
        )

        self.plot_toolbar = PlotToolbar(
            self.canvas,
            lambda: self.canvas.axes,
            self.canvas.render,
            self._plot_data,
        )

        self.canvas.view_hook = (
            self.plot_toolbar.reapply_view
        )

        self.plot_panel = build_plot_panel(
            self.canvas,
            self.plot_toolbar,
            self,
        )

        self.history_panel = OneDHistoryPanel(
            self
        )

        self.history_toggle_button = QPushButton(
            "▶ Workflow History"
        )

        self.history_toggle_button.setCheckable(
            True
        )

        self.history_toggle_button.setChecked(
            False
        )

        self.history_toggle_button.setToolTip(
            "Show or hide analysis workflow history"
        )

        self.history_container = QWidget(
            self
        )

        self.history_container_layout = QVBoxLayout(
            self.history_container
        )

        self.history_container_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        self.history_container_layout.setSpacing(
            4
        )

        self.history_container_layout.addWidget(
            self.history_toggle_button
        )

        self.history_panel.setVisible(
            False
        )

        self.history_container_layout.addWidget(
            self.history_panel
        )

        self.history_container.setMinimumHeight(
            36
        )

        self.history_container.setMaximumHeight(
            36
        )

        self.controls_scroll_area = QScrollArea(
            self
        )

        self.controls_scroll_area.setWidgetResizable(
            True
        )

        self.controls_scroll_area.setFrameShape(
            QFrame.Shape.NoFrame
        )

        self.controls_scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

        self.controls_scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        self.controls_scroll_area.setWidget(
            self.controls
        )

        self.main_splitter = QSplitter(
            Qt.Orientation.Horizontal,
            self,
        )

        self.main_splitter.setChildrenCollapsible(
            False
        )

        self.main_splitter.addWidget(
            self.controls_scroll_area
        )

        self.main_splitter.addWidget(
            self.plot_panel
        )

        self.main_splitter.setStretchFactor(
            0,
            0,
        )

        self.main_splitter.setStretchFactor(
            1,
            1,
        )

        self.main_splitter.setSizes(
            [
                330,
                950,
            ]
        )

        layout.addWidget(
            self.main_splitter,
            1,
        )

        layout.addWidget(
            self.history_container,
            0,
        )

        self.setCentralWidget(
            central
        )

        apply_normal_spinbox_cursors(
            self
        )

    def _connect_signals(self):
        """Connect command-panel and history actions."""
        self.controls.import_requested.connect(
            self.import_data
        )

        self.controls.separate_xy_import_requested.connect(
            self.import_separate_x_y
        )

        self.controls.paste_data_requested.connect(
            self.import_pasted_data
        )

        self.controls.fit_seed_fill_requested.connect(
            self.fill_roi_fit_seeds
        )

        self.controls.fit_pick_toggled.connect(
            self._on_fit_pick_toggled
        )

        self.controls.fit_seed_centers_changed.connect(
            self.canvas.set_seed_centers
        )

        self.controls.fit_seeding_combo.currentTextChanged.connect(
            self._update_fit_pick_availability
        )

        self.plot_toolbar.point_picked.connect(
            self.controls.apply_picked_fit_center
        )

        self.plot_toolbar.mode_changed.connect(
            self.controls.set_fit_pick_checked
        )

        self.controls.plot_settings_changed.connect(
            self.on_plot_settings_changed
        )

        self.canvas.fill_settings = (
            self.controls.fill_controls.settings()
        )

        self.controls.fill_settings_changed.connect(
            self.canvas.set_fill_settings
        )

        self.controls.export_data_requested.connect(
            self.export_raw_data
        )

        self.controls.export_figure_requested.connect(
            self.export_figure
        )

        self.canvas.roi_changed.connect(
            self.set_roi
        )

        self.controls.roi_bounds_changed.connect(
            self.set_roi
        )

        self.controls.clear_roi_requested.connect(
            self.clear_roi
        )

        self.controls.baseline_preview_requested.connect(
            self.preview_baseline
        )

        self.controls.baseline_apply_requested.connect(
            self.apply_baseline
        )

        self.controls.baseline_reset_requested.connect(
            self.reset_baseline
        )

        self.controls.detect_peaks_requested.connect(
            self.run_peak_detection
        )

        self.controls.run_fit_requested.connect(
            self.run_roi_fit
        )

        self.controls.clear_fit_requested.connect(
            self.clear_roi_fit
        )

        self.controls.open_deconvolution_requested.connect(
            self.open_deconvolution_workbench
        )

        self.controls.clear_peaks_requested.connect(
            self.clear_detected_peaks
        )

        self.controls.export_peaks_requested.connect(
            self.export_detected_peaks
        )

        self.history_toggle_button.toggled.connect(
            self.toggle_history_panel
        )

        self.history_panel.undo_requested.connect(
            self.undo_action
        )

        self.history_panel.redo_requested.connect(
            self.redo_action
        )

    def _read_single_numeric_column(
        self,
        file_path: str | Path,
    ) -> np.ndarray:
        """Read one numeric value per row from an X or Y source file."""
        path = Path(
            file_path
        )

        suffix = path.suffix.lower()

        if suffix in {
            ".xlsx",
            ".xls",
            ".xlsm",
        }:
            frame = pd.read_excel(
                path,
                header=None,
            )

            if frame.empty:
                raise ValueError(
                    f"{path.name} does not contain any data."
                )

            numeric_columns = []

            for column_index in frame.columns:
                numeric_values = pd.to_numeric(
                    frame[column_index],
                    errors="coerce",
                ).dropna()

                if not numeric_values.empty:
                    numeric_columns.append(
                        numeric_values.to_numpy(
                            dtype=float
                        )
                    )

            if len(
                numeric_columns
            ) != 1:
                raise ValueError(
                    (
                        f"{path.name} must contain exactly "
                        "one numeric column."
                    )
                )

            values = numeric_columns[0]

        else:
            values_list = []

            try:
                with open(
                    path,
                    "r",
                    encoding="utf-8-sig",
                ) as source_file:
                    for line_number, raw_line in enumerate(
                        source_file,
                        start=1,
                    ):
                        text = raw_line.strip()

                        if not text or text.startswith(
                            "#"
                        ):
                            continue

                        text = text.split(
                            "#",
                            maxsplit=1,
                        )[0].strip()

                        text = text.rstrip(
                            ",;"
                        ).strip()

                        if not text:
                            continue

                        parts = text.replace(
                            "\t",
                            " ",
                        ).split()

                        if len(
                            parts
                        ) != 1:
                            raise ValueError(
                                (
                                    f"{path.name}, line "
                                    f"{line_number}: expected "
                                    "one numeric value per line."
                                )
                            )

                        try:
                            numeric_value = float(
                                parts[0]
                            )

                        except ValueError:
                            if not values_list:
                                continue

                            raise ValueError(
                                (
                                    f"{path.name}, line "
                                    f"{line_number}: "
                                    f"'{text}' is not numeric."
                                )
                            )

                        if not np.isfinite(
                            numeric_value
                        ):
                            raise ValueError(
                                (
                                    f"{path.name}, line "
                                    f"{line_number}: value must "
                                    "be finite."
                                )
                            )

                        values_list.append(
                            numeric_value
                        )

            except UnicodeDecodeError as exc:
                raise ValueError(
                    (
                        f"Could not decode {path.name} as "
                        "a UTF-8 text data file."
                    )
                ) from exc

            values = np.asarray(
                values_list,
                dtype=float,
            )

        if values.size < 2:
            raise ValueError(
                (
                    f"{path.name} contains only {values.size} "
                    "numeric value. At least two values "
                    "are required."
                )
            )

        if not np.all(
            np.isfinite(
                values
            )
        ):
            raise ValueError(
                f"{path.name} contains NaN or infinity."
            )

        return values

    def import_separate_x_y(self):
        """Import X and Y values from two separate one-column files."""
        file_filter = (
            "Supported data files "
            "(*.csv *.txt *.dat *.tsv *.xlsx *.xls *.xlsm);;"
            "CSV files (*.csv);;"
            "Text files (*.txt *.dat *.tsv);;"
            "Excel files (*.xlsx *.xls *.xlsm);;"
            "All files (*)"
        )

        x_file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select X Values File",
            "",
            file_filter,
        )

        if not x_file_path:
            return

        y_file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Y Values File",
            "",
            file_filter,
        )

        if not y_file_path:
            return

        try:
            x_values = self._read_single_numeric_column(
                x_file_path
            )

            y_values = self._read_single_numeric_column(
                y_file_path
            )

            if x_values.size != y_values.size:
                raise ValueError(
                    (
                        "The X and Y files must contain the "
                        "same number of numeric values.\n\n"
                        f"X file: {x_values.size} values\n"
                        f"Y file: {y_values.size} values"
                    )
                )

            if x_values.size < 2:
                raise ValueError(
                    "At least two paired X/Y values are required."
                )

            if not np.all(
                np.isfinite(
                    x_values
                )
            ) or not np.all(
                np.isfinite(
                    y_values
                )
            ):
                raise ValueError(
                    "X and Y values must all be finite."
                )

            sort_order = np.argsort(
                x_values
            )

            x_values = x_values[
                sort_order
            ]

            y_values = y_values[
                sort_order
            ]

            dataset_name = (
                f"{Path(x_file_path).stem}"
                "_plus_"
                f"{Path(y_file_path).stem}"
            )

            self._load_separate_xy_dataset(
                x_values=x_values,
                y_values=y_values,
                dataset_name=dataset_name,
                x_file_path=x_file_path,
                y_file_path=y_file_path,
            )

        except Exception as exc:
            show_error_dialog(
                self,
                "Separate X/Y Import Failed",
                str(exc),
            )

            self.set_status_message(
                "Separate X/Y import failed."
            )

    def import_data(self):
        """Open a file dialog and load user-selected X and Y columns."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import 1D X-Y Data",
            "",
            (
                "Supported data files "
                "(*.csv *.txt *.dat *.tsv);;"
                "CSV files (*.csv);;"
                "Text files (*.txt *.dat *.tsv);;"
                "All files (*)"
            ),
        )

        if not file_path:
            return

        try:
            table = load_table(
                file_path
            )

            column_names = get_column_names(
                table
            )

            if len(column_names) < 2:
                raise ValueError(
                    "The selected file must contain "
                    "at least two columns."
                )

            x_column, accepted = (
                QInputDialog.getItem(
                    self,
                    "Select X Column",
                    "X-axis column:",
                    column_names,
                    0,
                    False,
                )
            )

            if not accepted:
                return

            default_y_index = min(
                1,
                len(column_names) - 1,
            )

            y_column, accepted = (
                QInputDialog.getItem(
                    self,
                    "Select Y Column",
                    "Y-axis column:",
                    column_names,
                    default_y_index,
                    False,
                )
            )

            if not accepted:
                return

            self.load_selected_columns(
                file_path,
                x_column,
                y_column,
            )

        except Exception as exc:
            show_error_dialog(
                self,
                "1D Data Import Failed",
                str(exc),
            )

            self.set_status_message(
                "Data import failed."
            )

    def load_selected_columns(
        self,
        file_path: str | Path,
        x_column: int | str,
        y_column: int | str,
    ):
        """Create a validated 1D dataset from selected table columns."""
        dataset = self._build_dataset_with_duplicate_choice(
            lambda policy: create_one_d_dataset(
                file_path,
                x_column,
                y_column,
                duplicate_policy=policy,
            )
        )

        if dataset is None:
            self.set_status_message(
                "Data import cancelled."
            )

            return

        self.set_dataset(
            dataset
        )

    def _build_dataset_with_duplicate_choice(self, build):
        """Call build(duplicate_policy); offer to average y at repeated x.

        Returns the dataset, or None when the user cancels.
        """
        try:
            return build(
                DUPLICATE_X_ERROR
            )

        except DuplicateXError as exc:
            box = QMessageBox(
                self
            )

            box.setIcon(
                QMessageBox.Icon.Warning
            )

            box.setWindowTitle(
                "Repeated X Values"
            )

            box.setText(
                str(exc)
            )

            average_button = box.addButton(
                "Average y at repeated x",
                QMessageBox.ButtonRole.AcceptRole,
            )

            box.addButton(
                QMessageBox.StandardButton.Cancel
            )

            box.exec()

            if box.clickedButton() is not average_button:
                return None

            return build(
                DUPLICATE_X_AVERAGE
            )

    def _load_separate_xy_dataset(
        self,
        x_values,
        y_values,
        dataset_name: str,
        x_file_path: str,
        y_file_path: str,
    ):
        """Create and activate a dataset from separate X/Y files."""
        dataset = self._build_dataset_with_duplicate_choice(
            lambda policy: create_one_d_dataset_from_arrays(
                x_values=x_values,
                y_values=y_values,
                dataset_name=dataset_name,
                x_label="X",
                y_label="Y",
                source_path=x_file_path,
                metadata={
                    "x_file": str(
                        Path(
                            x_file_path
                        )
                    ),
                    "y_file": str(
                        Path(
                            y_file_path
                        )
                    ),
                },
                duplicate_policy=policy,
            )
        )

        if dataset is None:
            self.set_status_message(
                "Separate X/Y import cancelled."
            )

            return

        self.set_dataset(
            dataset
        )

        self.set_status_message(
            (
                "Loaded separate X/Y data: "
                f"{Path(x_file_path).name} + "
                f"{Path(y_file_path).name}"
            )
        )

    def import_pasted_data(self):
        """Import X and Y values typed or pasted into the paste grid."""
        dialog = PasteDataDialog(
            self
        )

        if not dialog.exec():
            return

        try:
            dataset = self._build_dataset_with_duplicate_choice(
                lambda policy: create_one_d_dataset_from_values(
                    dialog.x_values,
                    dialog.y_values,
                    dataset_name="pasted_data",
                    x_label="X",
                    y_label="Y",
                    duplicate_policy=policy,
                )
            )

            if dataset is None:
                self.set_status_message(
                    "Paste import cancelled."
                )

                return

            self.set_dataset(
                dataset
            )

            self.set_status_message(
                f"Loaded pasted data: {len(dialog.x_values)} values."
            )

        except Exception as exc:
            show_error_dialog(
                self,
                "Paste Data Failed",
                str(exc),
            )

            self.set_status_message(
                "Paste import failed."
            )

    def set_dataset(
        self,
        dataset: OneDDataset,
    ):
        """Start a new analysis session from an imported X-Y dataset."""
        state = OneDAnalysisState(
            dataset=dataset
        )

        x_min, x_max = dataset.x_range

        x_span = x_max - x_min

        state.roi.start = (
            x_min + 0.10 * x_span
        )

        state.roi.end = (
            x_min + 0.90 * x_span
        )

        state.roi.active = True

        state.add_processing_step(
            "Imported X-Y dataset",
            {
                "dataset_name": dataset.dataset_name,
                "point_count": dataset.point_count,
                "roi_start": state.roi.start,
                "roi_end": state.roi.end,
            },
        )

        self.history_manager.clear()

        self.analysis_state = state

        self.current_dataset = dataset

        self.history_manager.push_state(
            state,
            "Imported X-Y dataset",
        )

        self.plot_toolbar.set_mode(
            "normal"
        )

        self.plot_toolbar.clear_view()

        self.apply_analysis_state(
            state,
            fit_to_data=True,
        )

        self.set_status_message(
            f"Loaded {dataset.point_count} "
            "X-Y data points."
        )

    def _plot_data(self):
        """Return the current x/y arrays for the inspect tool."""
        if self.current_dataset is None:
            return None

        return (
            self.current_dataset.x_values,
            self.current_dataset.y_values,
        )

    def apply_analysis_state(
        self,
        state: OneDAnalysisState,
        fit_to_data: bool = False,
    ):
        """Apply an analysis snapshot and refresh every linked widget."""
        self.analysis_state = state

        self.current_dataset = state.dataset

        self.controls.set_dataset_summary(
            state.dataset
        )

        self.canvas.set_analysis_state(
            state,
            redraw=False,
        )

        self.canvas.set_plot_settings(
            self.controls.get_plot_settings(),
            redraw=True,
        )

        if fit_to_data:
            self.canvas.fit_to_data()

        self.controls.set_peak_results(
            state.detected_peaks
        )

        roi_bounds = state.roi.normalized_bounds()

        if roi_bounds is None:
            self.controls.set_roi_controls(
                state.dataset,
                None,
                None,
            )

        else:
            self.controls.set_roi_controls(
                state.dataset,
                roi_bounds[0],
                roi_bounds[1],
            )

        if roi_bounds is None:
            self.controls.set_deconvolution_available(
                False,
                "Drag ROI boundaries on the plot first.",
            )

        else:
            roi_mask = (
                (state.dataset.x_values >= roi_bounds[0])
                & (state.dataset.x_values <= roi_bounds[1])
            )

            point_count = int(
                roi_mask.sum()
            )

            available = point_count >= 8

            self.controls.set_deconvolution_available(
                available,
                (
                    f"ROI contains {point_count} points."
                    if available
                    else (
                        "ROI needs at least 8 points "
                        "for deconvolution."
                    )
                ),
            )

        self.controls.clear_fit_button.setEnabled(
            state.fit_result is not None
        )

        self.refresh_history_panel()

    def push_history_state(
        self,
        action_name: str,
    ):
        """Save current state as an undoable scientific workflow action."""
        if self.analysis_state is None:
            return

        self.history_manager.push_state(
            self.analysis_state,
            action_name,
        )

        self.refresh_history_panel()

    def toggle_history_panel(
        self,
        checked: bool,
    ):
        """Expand or collapse history without permanently shrinking the plot."""
        self.history_panel.setVisible(
            checked
        )

        if checked:
            self.history_toggle_button.setText(
                "▼ Workflow History"
            )

            self.history_container.setMinimumHeight(
                160
            )

            self.history_container.setMaximumHeight(
                220
            )

        else:
            self.history_toggle_button.setText(
                "▶ Workflow History"
            )

            self.history_container.setMinimumHeight(
                36
            )

            self.history_container.setMaximumHeight(
                36
            )

    def refresh_history_panel(self):
        """Refresh history entries and Undo/Redo availability."""
        self.history_panel.set_history_entries(
            self.history_manager.history_entries()
        )

        self.history_panel.set_undo_redo_state(
            self.history_manager.can_undo(),
            self.history_manager.can_redo(),
        )

    def set_roi(
        self,
        start: float,
        end: float,
    ):
        """Apply numeric ROI bounds to the current non-destructive state."""
        if self.analysis_state is None:
            return

        if self.current_dataset is None:
            return

        roi_start, roi_end = normalize_roi(
            start,
            end,
        )

        x_min, x_max = self.current_dataset.x_range

        roi_start = min(
            max(
                roi_start,
                x_min,
            ),
            x_max,
        )

        roi_end = min(
            max(
                roi_end,
                x_min,
            ),
            x_max,
        )

        roi_start, roi_end = normalize_roi(
            roi_start,
            roi_end,
        )

        updated_state = deepcopy(
            self.analysis_state
        )

        updated_state.roi.start = roi_start

        updated_state.roi.end = roi_end

        updated_state.roi.active = True

        updated_state.add_processing_step(
            "Selected ROI",
            {
                "start": roi_start,
                "end": roi_end,
            },
        )

        self.analysis_state = updated_state

        self.push_history_state(
            f"Selected ROI: "
            f"{roi_start:.6g} to {roi_end:.6g}"
        )

        self.apply_analysis_state(
            updated_state
        )

        self.set_status_message(
            f"ROI selected: "
            f"{roi_start:.6g} to {roi_end:.6g}"
        )

    def clear_roi(self):
        """Clear ROI bounds and return the active scope to full data."""
        if self.analysis_state is None:
            return

        if not self.analysis_state.roi.active:
            self.set_status_message(
                "Full dataset is already active."
            )

            return

        updated_state = deepcopy(
            self.analysis_state
        )

        updated_state.roi.clear()

        updated_state.add_processing_step(
            "Cleared ROI"
        )

        self.analysis_state = updated_state

        self.push_history_state(
            "Cleared ROI"
        )

        self.apply_analysis_state(
            updated_state
        )

        self.set_status_message(
            "ROI cleared; full dataset is active."
        )

    def use_full_dataset(self):
        """Explicitly select the full dataset as the processing range."""
        self.clear_roi()

    def _baseline_input_data(
        self,
        scope: str,
    ) -> tuple:
        """Return X, Y, and full-length mask for a baseline operation."""
        if self.current_dataset is None:
            raise ValueError(
                "Import a dataset before baseline correction."
            )

        x_values = self.current_dataset.x_values

        y_values = self.current_dataset.y_values

        selected_scope = str(
            scope
        ).strip()

        if selected_scope == "Selected ROI":
            bounds = (
                self.analysis_state
                .roi
                .normalized_bounds()
                if self.analysis_state is not None
                else None
            )

            if bounds is None:
                raise ValueError(
                    "Select an ROI before choosing "
                    "'Selected ROI'."
                )

            mask = (
                (x_values >= bounds[0])
                & (x_values <= bounds[1])
            )

            if int(mask.sum()) < 3:
                raise ValueError(
                    "The selected ROI must contain "
                    "at least three data points."
                )

            return (
                x_values[mask],
                y_values[mask],
                mask,
            )

        mask = np.ones(
            x_values.shape,
            dtype=bool,
        )

        return (
            x_values,
            y_values,
            mask,
        )


    def _calculate_full_baseline_result(
        self,
        options: dict,
    ):
        """Calculate a full-length result from full-data or ROI baseline options."""
        if self.current_dataset is None:
            raise ValueError(
                "Import a dataset before baseline correction."
            )

        scope = str(
            options.get(
                "scope",
                "Full Dataset",
            )
        )

        x_selected, y_selected, mask = (
            self._baseline_input_data(
                scope
            )
        )

        method = str(
            options.get(
                "method",
                "None",
            )
        )

        result = calculate_baseline(
            x_selected,
            y_selected,
            method,
            options,
        )

        full_y = self.current_dataset.y_values

        full_baseline = np.zeros_like(
            full_y,
            dtype=float,
        )

        full_corrected = full_y.copy()

        full_baseline[mask] = (
            result.baseline_values
        )

        full_corrected[mask] = (
            result.corrected_values
        )

        result.baseline_values = full_baseline

        result.corrected_values = full_corrected

        result.parameters = {
            **dict(
                result.parameters
            ),
            "scope": scope,
        }

        return result


    def preview_baseline(
        self,
        options: dict,
    ):
        """Show a temporary baseline preview without adding history."""
        if self.analysis_state is None:
            return

        try:
            preview_result = (
                self._calculate_full_baseline_result(
                    options
                )
            )

            preview_state = deepcopy(
                self.analysis_state
            )

            preview_state.baseline_result = (
                preview_result
            )

            self.canvas.set_analysis_state(
                preview_state
            )

            self.canvas.set_plot_settings(
                self.controls.get_plot_settings()
            )

            self.set_status_message(
                "Baseline preview shown. "
                "Click Apply Baseline to save it."
            )

        except Exception as exc:
            show_error_dialog(
                self,
                "Baseline Preview Failed",
                str(exc),
            )

            self.set_status_message(
                "Baseline preview failed."
            )


    def apply_baseline(
        self,
        options: dict,
    ):
        """Apply a baseline correction as an undoable analysis state."""
        if self.analysis_state is None:
            return

        try:
            baseline_result = (
                self._calculate_full_baseline_result(
                    options
                )
            )

            updated_state = deepcopy(
                self.analysis_state
            )

            updated_state.baseline_result = (
                baseline_result
            )

            updated_state.add_processing_step(
                "Applied baseline correction",
                {
                    "method": baseline_result.method,
                    **dict(
                        baseline_result.parameters
                    ),
                },
            )

            self.analysis_state = updated_state

            self.push_history_state(
                f"Applied {baseline_result.method} baseline"
            )

            self.apply_analysis_state(
                updated_state
            )

            self.set_status_message(
                f"{baseline_result.method} baseline applied."
            )

        except Exception as exc:
            show_error_dialog(
                self,
                "Baseline Correction Failed",
                str(exc),
            )

            self.set_status_message(
                "Baseline correction failed."
            )


    def reset_baseline(self):
        """Remove the applied baseline correction as an undoable action."""
        if self.analysis_state is None:
            return

        if self.analysis_state.baseline_result is None:
            self.set_status_message(
                "No applied baseline is available to reset."
            )

            return

        updated_state = deepcopy(
            self.analysis_state
        )

        updated_state.baseline_result = None

        updated_state.add_processing_step(
            "Reset baseline correction"
        )

        self.analysis_state = updated_state

        self.push_history_state(
            "Reset baseline correction"
        )

        self.apply_analysis_state(
            updated_state
        )

        self.set_status_message(
            "Baseline correction reset."
        )

    def run_roi_fit(
        self,
        options: dict,
    ):
        """Fit active ROI, or the full dataset when no ROI is selected."""
        if self.analysis_state is None:
            return

        if self.current_dataset is None:
            return

        try:
            if options.get("seed_error"):
                raise ValueError(
                    options["seed_error"]
                )

            data = self._roi_fit_data(
                options
            )

            y_values = data["y_values"]

            mask = data["mask"]

            x_fit = data["x_fit"]

            y_fit = data["y_fit"]

            bounds = data["bounds"]

            fit_scope = data["fit_scope"]

            fit_data_source = data["fit_data_source"]

            model_name = str(
                options.get(
                    "model_name",
                    "Gaussian",
                )
            )

            baseline_mode = str(
                options.get(
                    "baseline_mode",
                    "None",
                )
            )

            peak_count = int(
                options.get(
                    "peak_count",
                    1,
                )
            )

            seed_parameters = options.get(
                "seed_parameters"
            )

            if seed_parameters is not None:
                low = float(np.min(x_fit))

                high = float(np.max(x_fit))

                for number, seed in enumerate(
                    seed_parameters,
                    start=1,
                ):
                    if not low <= seed["center"] <= high:
                        raise ValueError(
                            f"Peak {number}: the center "
                            f"{seed['center']:g} is outside the "
                            f"fitting range ({low:g} to {high:g})."
                        )

            roi_fit_result = fit_multiple_peaks(
                x_fit,
                y_fit,
                model_name=model_name,
                baseline_mode=baseline_mode,
                peak_count=peak_count,
                seed_parameters=seed_parameters,
            )

            if roi_fit_result.fit_status != "success":
                message = (
                    roi_fit_result.error_message
                    or "Fit did not converge."
                )

                raise RuntimeError(
                    message
                )

            fit_window_result = deepcopy(
                roi_fit_result
            )

            full_fit_result = deepcopy(
                roi_fit_result
            )

            full_total_fit = np.full(
                y_values.shape,
                np.nan,
                dtype=float,
            )

            full_total_fit[mask] = (
                roi_fit_result.total_fitted_curve
            )

            full_residual = np.full(
                y_values.shape,
                np.nan,
                dtype=float,
            )

            if roi_fit_result.residual is not None:
                full_residual[mask] = (
                    roi_fit_result.residual
                )

            full_components = []

            for component in roi_fit_result.component_curves:
                full_component = np.full(
                    y_values.shape,
                    np.nan,
                    dtype=float,
                )

                full_component[mask] = component

                full_components.append(
                    full_component
                )

            full_baseline_curve = None

            if roi_fit_result.baseline_curve is not None:
                full_baseline_curve = np.full(
                    y_values.shape,
                    np.nan,
                    dtype=float,
                )

                full_baseline_curve[mask] = (
                    roi_fit_result.baseline_curve
                )

            full_fit_result.total_fitted_curve = (
                full_total_fit
            )

            full_fit_result.residual = (
                full_residual
            )

            full_fit_result.component_curves = (
                full_components
            )

            full_fit_result.baseline_curve = (
                full_baseline_curve
            )

            updated_state = deepcopy(
                self.analysis_state
            )

            updated_state.fit_result = (
                full_fit_result
            )

            updated_state.add_processing_step(
                "Completed peak fit",
                {
                    "scope": fit_scope,
                    "model_name": model_name,
                    "fit_data_source": fit_data_source,
                    "baseline_mode": baseline_mode,
                    "peak_count": peak_count,
                    "seeding": options.get("seeding", "Auto"),
                    "seeds": seed_parameters,
                    "r_squared": roi_fit_result.r_squared,
                    "aic": roi_fit_result.aic,
                    "bic": roi_fit_result.bic,
                },
            )

            self.analysis_state = updated_state

            self.push_history_state(
                f"Completed {peak_count}-peak "
                f"{model_name} fit using "
                f"{fit_data_source.lower()}."
            )

            self.apply_analysis_state(
                updated_state
            )

            self.controls.clear_fit_button.setEnabled(
                True
            )

            title = (
                f"{model_name} Fit — {fit_scope}"
            )

            if self.fit_results_window is not None:
                self.fit_results_window.close()

            self.fit_results_window = OneDFitWindow(
                x_values=x_fit,
                y_values=y_fit,
                fit_result=fit_window_result,
                x_label=self.current_dataset.x_label,
                y_label=self.current_dataset.y_label,
                title=title,
                roi_bounds=bounds,
                baseline_mode=baseline_mode,
                x_unit=self.current_dataset.x_unit,
                y_unit=self.current_dataset.y_unit,
                parent=self,
            )

            self.fit_results_window.show()

            self.fit_results_window.raise_()

            self.fit_results_window.activateWindow()

            self.set_status_message(
                f"Completed {peak_count}-peak "
                f"{model_name} fit."
            )

        except Exception as exc:
            show_error_dialog(
                self,
                "ROI Peak Fitting Failed",
                str(exc),
            )

            self.set_status_message(
                "ROI peak fitting failed."
            )

    def _roi_fit_data(
        self,
        options: dict,
    ) -> dict:
        """Select the data the ROI fit uses; raise ValueError on problems."""
        x_values = self.current_dataset.x_values

        y_values = self.current_dataset.y_values

        fit_data_source = str(
            options.get(
                "fit_data_source",
                "Raw ROI data",
            )
        ).strip()

        if fit_data_source == "Baseline-corrected ROI data":
            baseline_result = (
                self.analysis_state.baseline_result
            )

            corrected_values = (
                baseline_result.corrected_values
                if baseline_result is not None
                else None
            )

            if corrected_values is None:
                raise ValueError(
                    "No applied baseline correction is available. "
                    "Choose 'Raw ROI data' or apply a baseline "
                    "correction first."
                )

            if corrected_values.size != y_values.size:
                raise ValueError(
                    "The stored baseline-corrected data does not "
                    "match the current dataset length."
                )

            y_values = corrected_values

        bounds = (
            self.analysis_state.roi.normalized_bounds()
        )

        if bounds is None:
            mask = np.ones(
                x_values.shape,
                dtype=bool,
            )

            fit_scope = "Full Dataset"

        else:
            mask = (
                (x_values >= bounds[0])
                & (x_values <= bounds[1])
            )

            fit_scope = (
                f"ROI: {bounds[0]:.6g} "
                f"to {bounds[1]:.6g}"
            )

        if int(mask.sum()) < 8:
            raise ValueError(
                "The selected fitting range must contain "
                "at least eight data points."
            )

        return {
            "x_values": x_values,
            "y_values": y_values,
            "mask": mask,
            "x_fit": x_values[mask],
            "y_fit": y_values[mask],
            "bounds": bounds,
            "fit_scope": fit_scope,
            "fit_data_source": fit_data_source,
        }

    def fill_roi_fit_seeds(
        self,
        options: dict,
    ):
        """Fill the ROI fit seed table with the automatic values."""
        if (
            self.current_dataset is None
            or self.analysis_state is None
        ):
            return

        try:
            data = self._roi_fit_data(
                options
            )

            seeds = automatic_seed_parameters(
                data["x_fit"],
                data["y_fit"],
                int(
                    options.get(
                        "peak_count",
                        1,
                    )
                ),
            )

            self.controls.set_fit_seed_rows(
                seeds
            )

        except Exception as exc:
            show_error_dialog(
                self,
                "Seed Values Unavailable",
                str(exc),
            )

    def _on_fit_pick_toggled(
        self,
        checked: bool,
    ):
        self.plot_toolbar.set_mode(
            "pick" if checked else "normal"
        )

    def _update_fit_pick_availability(
        self,
        text: str,
    ):
        self.plot_toolbar.set_pick_available(
            text == "Manual"
        )

    def open_deconvolution_workbench(self):
        """Open dedicated deconvolution workspace for the active ROI."""
        if self.analysis_state is None:
            return

        if self.current_dataset is None:
            return

        bounds = (
            self.analysis_state
            .roi
            .normalized_bounds()
        )

        if bounds is None:
            show_error_dialog(
                self,
                "ROI Required",
                (
                    "Drag the ROI boundaries on the "
                    "main plot before opening "
                    "deconvolution."
                ),
            )

            return

        x_values = self.current_dataset.x_values

        y_values = self.current_dataset.y_values

        if (
            self.analysis_state.baseline_result
            is not None
            and self.analysis_state.baseline_result
            .corrected_values
            is not None
        ):
            corrected = (
                self.analysis_state.baseline_result
                .corrected_values
            )

            if corrected.size == y_values.size:
                y_values = corrected

        mask = (
            (x_values >= bounds[0])
            & (x_values <= bounds[1])
        )

        if int(mask.sum()) < 8:
            show_error_dialog(
                self,
                "ROI Too Small",
                (
                    "Select an ROI containing at least "
                    "eight data points before opening "
                    "deconvolution."
                ),
            )

            return

        x_roi = x_values[
            mask
        ]

        y_roi = y_values[
            mask
        ]

        roi_text = (
            f"ROI: {bounds[0]:.6g} "
            f"to {bounds[1]:.6g}"
        )

        if self.deconvolution_window is not None:
            self.deconvolution_window.close()

        self.deconvolution_window = (
            OneDDeconvolutionWindow(
                x_values=x_roi,
                y_values=y_roi,
                x_label=self.current_dataset.x_label,
                y_label=self.current_dataset.y_label,
                roi_text=roi_text,
                parent=self,
            )
        )

        self.deconvolution_window.show()

        self.deconvolution_window.raise_()

        self.deconvolution_window.activateWindow()

        self.deconvolution_window.fit_accepted.connect(
            self.accept_deconvolution_fit
        )

    def accept_deconvolution_fit(
        self,
        payload: dict,
    ):
        """Accept ROI deconvolution result into main workbench state."""
        if self.analysis_state is None:
            return

        if self.current_dataset is None:
            return

        roi_fit_result = payload.get(
            "fit_result"
        )

        if roi_fit_result is None:
            return

        bounds = (
            self.analysis_state
            .roi
            .normalized_bounds()
        )

        if bounds is None:
            show_error_dialog(
                self,
                "ROI Changed",
                (
                    "The main ROI is no longer active. "
                    "Run deconvolution again for the "
                    "current selection."
                ),
            )

            return

        x_values = self.current_dataset.x_values

        mask = (
            (x_values >= bounds[0])
            & (x_values <= bounds[1])
        )

        roi_point_count = int(
            mask.sum()
        )

        if roi_point_count != self.deconvolution_window.x_values.size:
            show_error_dialog(
                self,
                "ROI Changed",
                (
                    "The ROI was changed after the "
                    "deconvolution window opened. "
                    "Reopen deconvolution for the "
                    "current ROI."
                ),
            )

            return

        full_fit_result = deepcopy(
            roi_fit_result
        )

        full_total_fit = np.full(
            x_values.shape,
            np.nan,
            dtype=float,
        )

        full_total_fit[mask] = (
            roi_fit_result.total_fitted_curve
        )

        full_residual = np.full(
            x_values.shape,
            np.nan,
            dtype=float,
        )

        if roi_fit_result.residual is not None:
            full_residual[mask] = (
                roi_fit_result.residual
            )

        full_components = []

        for component in roi_fit_result.component_curves:
            full_component = np.full(
                x_values.shape,
                np.nan,
                dtype=float,
            )

            full_component[mask] = component

            full_components.append(
                full_component
            )

        full_baseline_curve = None

        if roi_fit_result.baseline_curve is not None:
            full_baseline_curve = np.full(
                x_values.shape,
                np.nan,
                dtype=float,
            )

            full_baseline_curve[mask] = (
                roi_fit_result.baseline_curve
            )

        full_fit_result.total_fitted_curve = (
            full_total_fit
        )

        full_fit_result.residual = (
            full_residual
        )

        full_fit_result.component_curves = (
            full_components
        )

        full_fit_result.baseline_curve = (
            full_baseline_curve
        )

        updated_state = deepcopy(
            self.analysis_state
        )

        updated_state.fit_result = (
            full_fit_result
        )

        updated_state.add_processing_step(
            "Accepted ROI deconvolution",
            {
                "mode": payload.get(
                    "mode"
                ),
                "model_name": payload.get(
                    "model_name"
                ),
                "baseline_mode": payload.get(
                    "baseline_mode"
                ),
                "peak_count": payload.get(
                    "peak_count"
                ),
                "recommended_peak_count": payload.get(
                    "recommended_peak_count"
                ),
                "r_squared": roi_fit_result.r_squared,
                "aic": roi_fit_result.aic,
                "bic": roi_fit_result.bic,
            },
        )

        self.analysis_state = updated_state

        self.push_history_state(
            (
                "Accepted deconvolution: "
                f"{payload.get('peak_count')} peak(s)"
            )
        )

        self.apply_analysis_state(
            updated_state
        )

        self.controls.clear_fit_button.setEnabled(
            True
        )

        self.set_status_message(
            "ROI deconvolution accepted "
            "in the main plotter."
        )

    def clear_roi_fit(self):
        """Remove the current fit result as an undoable analysis action."""
        if self.analysis_state is None:
            return

        if self.analysis_state.fit_result is None:
            self.set_status_message(
                "No fit result is available to clear."
            )

            return

        updated_state = deepcopy(
            self.analysis_state
        )

        updated_state.fit_result = None

        updated_state.add_processing_step(
            "Cleared peak fit"
        )

        self.analysis_state = updated_state

        self.push_history_state(
            "Cleared peak fit"
        )

        self.apply_analysis_state(
            updated_state
        )

        self.controls.clear_fit_button.setEnabled(
            False
        )

        if self.fit_results_window is not None:
            self.fit_results_window.close()

            self.fit_results_window = None

        self.set_status_message(
            "Peak fit cleared."
        )

    def _peak_detection_input_data(
        self,
        scope: str,
    ) -> tuple:
        """Return X, active Y, and index mask for peak detection."""
        if self.current_dataset is None:
            raise ValueError(
                "Import a dataset before detecting peaks."
            )

        x_values = self.current_dataset.x_values

        y_values = self.current_dataset.y_values

        if (
            self.analysis_state is not None
            and self.analysis_state.baseline_result
            is not None
            and self.analysis_state.baseline_result
            .corrected_values
            is not None
        ):
            corrected = (
                self.analysis_state.baseline_result
                .corrected_values
            )

            if corrected.size == y_values.size:
                y_values = corrected

        selected_scope = str(
            scope
        ).strip()

        if selected_scope == "Selected ROI":
            bounds = (
                self.analysis_state
                .roi
                .normalized_bounds()
                if self.analysis_state is not None
                else None
            )

            if bounds is None:
                raise ValueError(
                    "Select an ROI before choosing "
                    "'Selected ROI'."
                )

            mask = (
                (x_values >= bounds[0])
                & (x_values <= bounds[1])
            )

            if int(mask.sum()) < 3:
                raise ValueError(
                    "The selected ROI must contain "
                    "at least three data points."
                )

            return (
                x_values[mask],
                y_values[mask],
                mask,
            )

        mask = np.ones(
            x_values.shape,
            dtype=bool,
        )

        return (
            x_values,
            y_values,
            mask,
        )


    def run_peak_detection(
        self,
        options: dict,
    ):
        """Detect peak locations using simplified user controls."""
        if self.analysis_state is None:
            return

        try:
            x_selected, y_selected, mask = (
                self._peak_detection_input_data(
                    options.get(
                        "scope",
                        "Full Dataset",
                    )
                )
            )

            y_min = float(
                np.min(
                    y_selected
                )
            )

            y_max = float(
                np.max(
                    y_selected
                )
            )

            y_range = y_max - y_min

            height_fraction = float(
                options.get(
                    "height_fraction",
                    0.0,
                )
            )

            if height_fraction <= 0:
                minimum_height = None

            else:
                minimum_height = (
                    y_min
                    + height_fraction
                    * y_range
                )

            point_count = int(
                x_selected.size
            )

            spacing_level = int(
                options.get(
                    "spacing_level",
                    1,
                )
            )

            minimum_distance = max(
                1,
                int(
                    round(
                        1
                        + (
                            spacing_level - 1
                        )
                        * max(
                            1,
                            point_count - 1,
                        )
                        / 99
                    )
                ),
            )

            detected = detect_peaks(
                x_selected,
                y_selected,
                minimum_height=minimum_height,
                minimum_distance=minimum_distance,
                ignore_sharp_noise=bool(
                    options.get(
                        "ignore_sharp_noise",
                        False,
                    )
                ),
            )

            original_indices = np.flatnonzero(
                mask
            )

            for peak in detected:
                peak.index = int(
                    original_indices[
                        peak.index
                    ]
                )

            updated_state = deepcopy(
                self.analysis_state
            )

            updated_state.detected_peaks = detected

            updated_state.add_processing_step(
                "Detected peak locations",
                {
                    "scope": options.get(
                        "scope",
                        "Full Dataset",
                    ),
                    "peak_count": len(
                        detected
                    ),
                    "height_fraction": height_fraction,
                    "minimum_height": minimum_height,
                    "spacing_level": spacing_level,
                    "minimum_distance_points": (
                        minimum_distance
                    ),
                    "ignore_sharp_noise": bool(
                        options.get(
                            "ignore_sharp_noise",
                            False,
                        )
                    ),
                },
            )

            self.analysis_state = updated_state

            self.push_history_state(
                f"Detected {len(detected)} peak(s)"
            )

            self.apply_analysis_state(
                updated_state
            )

            if detected:
                self.set_status_message(
                    f"Detected {len(detected)} peak(s)."
                )

            else:
                self.set_status_message(
                    "No peaks matched the selected settings."
                )

        except Exception as exc:
            show_error_dialog(
                self,
                "Peak Detection Failed",
                str(exc),
            )

            self.set_status_message(
                "Peak detection failed."
            )

    def export_detected_peaks(self):
        """Export the detected peak table with dataset metadata."""
        if (
            self.analysis_state is None
            or self.current_dataset is None
            or not self.analysis_state.detected_peaks
        ):
            self.set_status_message(
                "No detected peaks are available to export."
            )

            return

        default_name = (
            Path(
                str(self.current_dataset.dataset_name)
            ).stem
            + "_peaks.csv"
        )

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Detected Peaks",
            default_name,
            "CSV Files (*.csv)",
        )

        if not file_path:
            return

        try:
            path = export_detected_peaks_csv(
                file_path,
                self.analysis_state.detected_peaks,
                self.current_dataset,
            )

        except (
            OSError,
            ValueError,
        ) as exc:
            QMessageBox.critical(
                self,
                "Export failed",
                str(exc),
            )

            return

        self.set_status_message(
            f"Exported {len(self.analysis_state.detected_peaks)} "
            f"peak(s) to {path.name}."
        )

    def clear_detected_peaks(self):
        """Clear detected peaks as an undoable analysis action."""
        if self.analysis_state is None:
            return

        if not self.analysis_state.detected_peaks:
            self.set_status_message(
                "No detected peaks are available to clear."
            )

            return

        updated_state = deepcopy(
            self.analysis_state
        )

        updated_state.detected_peaks = []

        updated_state.add_processing_step(
            "Cleared detected peaks"
        )

        self.analysis_state = updated_state

        self.push_history_state(
            "Cleared detected peaks"
        )

        self.apply_analysis_state(
            updated_state
        )

        self.set_status_message(
            "Detected peaks cleared."
        )


    def undo_action(self):
        """Restore the preceding analysis-state snapshot."""
        previous_state = self.history_manager.undo()

        if previous_state is None:
            self.set_status_message(
                "No earlier workflow state is available."
            )

            return

        self.apply_analysis_state(
            previous_state
        )

        self.set_status_message(
            "Restored previous analysis state."
        )

    def redo_action(self):
        """Restore the next analysis-state snapshot."""
        next_state = self.history_manager.redo()

        if next_state is None:
            self.set_status_message(
                "No later workflow state is available."
            )

            return

        self.apply_analysis_state(
            next_state
        )

        self.set_status_message(
            "Restored next analysis state."
        )

    def on_plot_settings_changed(
        self,
        settings,
    ):
        """Immediately redraw the plot after a visual setting change."""
        self.canvas.set_plot_settings(
            settings
        )

        self.set_status_message(
            "Plot settings updated."
        )

    def export_raw_data(self):
        """Export raw and currently available derived 1D data as CSV."""
        if self.current_dataset is None:
            show_error_dialog(
                self,
                "No Data Available",
                (
                    "Import an X-Y dataset before "
                    "exporting data."
                ),
            )

            return

        default_name = (
            f"{self.current_dataset.dataset_name}"
            "_1d_export.csv"
        )

        output_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export 1D Data CSV",
            default_name,
            "CSV files (*.csv)",
        )

        if not output_path:
            return

        try:
            path = export_one_d_csv(
                output_path,
                self.current_dataset,
                self.analysis_state,
            )

            self.set_status_message(
                f"Exported CSV: {path.name}"
            )

        except Exception as exc:
            show_error_dialog(
                self,
                "1D CSV Export Failed",
                str(exc),
            )

            self.set_status_message(
                "CSV export failed."
            )

    def export_figure(self):
        """Export the current live 1D figure through the image dialog."""
        if self.current_dataset is None:
            show_error_dialog(
                self,
                "No Data Available",
                (
                    "Import an X-Y dataset before "
                    "exporting a figure."
                ),
            )

            return

        try:
            export_figure(
                self.canvas.figure,
                self,
                dpi=300,
            )

            self.set_status_message(
                "Figure export completed."
            )

        except Exception as exc:
            show_error_dialog(
                self,
                "1D Figure Export Failed",
                str(exc),
            )

            self.set_status_message(
                "Figure export failed."
            )

    def set_status_message(
        self,
        message: str,
    ):
        """Update main-window status bar and project-section status."""
        self.statusBar().showMessage(
            message
        )

        self.controls.set_status(
            message
        )

    def closeEvent(self, event):
        """Allow the 1D workbench to close normally."""
        event.accept()