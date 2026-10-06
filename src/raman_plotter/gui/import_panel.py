
from pathlib import Path
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QGroupBox, QLabel, QPushButton,
    QVBoxLayout, QWidget,
)

from ..core.constants import FITTING_MODELS


class ImportPanel(QWidget):
    """Create Window 1's import, validation, and fitting controls."""

    auto_detection_requested = Signal(str)
    files_changed = Signal()
    generate_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.file_paths = {"header": None, "x": None, "y": None}
        self.file_status_labels = {}
        self.validation_label = QLabel("No dataset selected")
        self.validation_label.setWordWrap(True)
        self.generate_button = QPushButton("Generate heat map")
        self.generate_button.setEnabled(False)
        self._create_ui()

    def _create_ui(self):
        layout = QVBoxLayout(self)
        import_group = QGroupBox("Import")
        import_layout = QVBoxLayout(import_group)
        auto_button = QPushButton("Auto-detect from folder")
        manual_button = QPushButton("Import files manually")
        auto_button.clicked.connect(self.start_auto_detection)
        manual_button.clicked.connect(self.start_manual_import)
        import_layout.addWidget(auto_button)
        import_layout.addWidget(manual_button)
        self.file_rows_layout = QFormLayout()
        self._create_file_row("header", "Header file")
        self._create_file_row("x", "X-axis file")
        self._create_file_row("y", "Y-data file")
        import_layout.addLayout(self.file_rows_layout)
        layout.addWidget(import_group)
        validation_group = QGroupBox("Dataset validation")
        validation_layout = QVBoxLayout(validation_group)
        validation_layout.addWidget(self.validation_label)
        layout.addWidget(validation_group)
        fitting_group = QGroupBox("Fitting model")
        fitting_layout = QFormLayout(fitting_group)
        self.model_combo = QComboBox()

        self.model_combo.addItems(
            FITTING_MODELS
        )

        self.model_combo.currentTextChanged.connect(
            self.update_generate_button_state
        )

        self.baseline_combo = QComboBox()

        self.baseline_combo.addItems(
            [
                "Constant",
                "Linear",
                "Polynomial degree 2",
            ]
        )

        self.baseline_combo.setCurrentText(
            "Constant"
        )

        fitting_layout.addRow(
            "Model:",
            self.model_combo,
        )

        fitting_layout.addRow(
            "Baseline:",
            self.baseline_combo,
        )
        layout.addWidget(fitting_group)
        self.generate_button.clicked.connect(self.generate_requested.emit)
        layout.addWidget(self.generate_button)
        layout.addStretch()

    def _create_file_row(self, role: str, label: str):
        button = QPushButton("Choose...")
        status = QLabel("Not selected")
        button.clicked.connect(lambda: self._choose_file(role))
        container = QWidget()
        row_layout = QVBoxLayout(container)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(button)
        row_layout.addWidget(status)
        self.file_rows_layout.addRow(label, container)
        self.file_status_labels[role] = status

    def start_auto_detection(self):
        """Open a folder dialog and emit the selected folder."""
        folder = QFileDialog.getExistingDirectory(self, "Select data folder")
        if folder:
            self.auto_detection_requested.emit(folder)

    def start_manual_import(self):
        """Reset file rows and enable individual file selection."""
        self.file_paths = {"header": None, "x": None, "y": None}
        for role in self.file_status_labels:
            self.update_file_status(role, "Not selected", "")
        self.validation_label.setText("Select header, X-axis, and Y-data files")
        self.update_generate_button_state()

    def _choose_file(self, role: str):
        path, _ = QFileDialog.getOpenFileName(self, f"Choose {role} file")
        if path:
            self.file_paths[role] = Path(path)
            self.update_file_status(role, "Reading", str(path))
            self.files_changed.emit()

    def choose_header_file(self):
        """Open header selection and return the selected path."""
        self._choose_file("header")
        return self.file_paths["header"]

    def choose_x_file(self):
        """Open X-axis selection and return the selected path."""
        self._choose_file("x")
        return self.file_paths["x"]

    def choose_y_file(self):
        """Open Y-data selection and return the selected path."""
        self._choose_file("y")
        return self.file_paths["y"]

    def update_file_status(self, file_role: str, status: str, message: str = ""):
        """Update one file row with a state and optional detail."""
        if file_role not in self.file_status_labels:
            raise KeyError(f"Unknown file role: {file_role}")
        prefix = {"Valid": "✓ ", "Invalid": "✗ ", "Warning": "⚠ "}.get(status, "")
        self.file_status_labels[file_role].setText(f"{prefix}{status}: {message}" if message else f"{prefix}{status}")
        self.update_generate_button_state()

    def update_validation_summary(self, report):
        """Display validation checks and update whether generation is allowed."""
        lines = []
        for item in report.items:
            symbol = "✓" if item.valid else "✗"
            lines.append(f"{symbol} {item.message}")
        self.validation_label.setText("<br>".join(lines) if lines else "No validation results")
        self._validation_is_valid = report.is_valid
        self.update_generate_button_state()

    def update_generate_button_state(self, *_):
        """Enable generation only when files and validation are ready."""
        files_ready = all(self.file_paths.values())
        validation_ready = getattr(self, "_validation_is_valid", False)
        model_ready = bool(self.get_selected_fit_model())
        self.generate_button.setEnabled(files_ready and validation_ready and model_ready)

    def get_selected_fit_model(self) -> str:
        """Return the selected fitting-model name."""
        return self.model_combo.currentText()

    def get_selected_baseline_type(self) -> str:
        """Return the baseline model selected in Window 1."""
        return self.baseline_combo.currentText()