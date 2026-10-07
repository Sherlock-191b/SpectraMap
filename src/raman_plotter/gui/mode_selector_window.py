from PySide6.QtCore import Qt

from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QApplication,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from .dialogs import (
    show_busy_dialog,
    show_error_dialog,
)


class ModeSelectorWindow(QMainWindow):
    """Allow the user to choose the 1D or 2D analysis workspace."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.one_d_window = None
        self.two_d_window = None

        self.setWindowTitle(
            "Spectral Plotter and Map Analyzer"
        )

        self.resize(
            900,
            500,
        )

        self._create_ui()

    def _create_ui(self):
        """Create the mode-selection interface."""
        central = QWidget()

        layout = QVBoxLayout(
            central
        )

        layout.setContentsMargins(
            40,
            35,
            40,
            35,
        )

        layout.setSpacing(20)

        title_label = QLabel(
            "Spectral Plotter and Map Analyzer"
        )

        title_label.setStyleSheet(
            """
            QLabel {
                font-size: 26px;
                font-weight: bold;
                color: #E5E7EB;
            }
            """
        )

        title_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        description_label = QLabel(
            "Choose the workspace that matches "
            "your dataset and analysis task."
        )

        description_label.setStyleSheet(
            """
            QLabel {
                font-size: 14px;
                color: #9CA3AF;
            }
            """
        )

        description_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        cards_layout = QHBoxLayout()

        cards_layout.setSpacing(25)

        one_d_card = self._create_mode_card(
            title="1D Plotter",
            description=(
                "Import, visualize, process, detect, "
                "and fit a single X-Y dataset."
            ),
            button_text="Open 1D Plotter",
            callback=self.open_one_d_plotter,
        )

        two_d_card = self._create_mode_card(
            title="2D Spectral Map Plotter",
            description=(
                "Import Header/X/Y spectral-map data, "
                "fit each pixel, and generate heat maps."
            ),
            button_text="Open 2D Plotter",
            callback=self.open_two_d_plotter,
        )

        cards_layout.addWidget(
            one_d_card
        )

        cards_layout.addWidget(
            two_d_card
        )

        version_label = QLabel(
            "Version 0.1  •  Developed by Sanju"
        )

        version_label.setStyleSheet(
            """
            QLabel {
                color: #9CA3AF;
                font-size: 11px;
            }
            """
        )

        version_label.setAlignment(
            Qt.AlignmentFlag.AlignRight
        )

        layout.addStretch()

        layout.addWidget(
            title_label
        )

        layout.addWidget(
            description_label
        )

        layout.addSpacing(10)

        layout.addLayout(
            cards_layout
        )

        layout.addStretch()

        layout.addWidget(
            version_label
        )

        self.setCentralWidget(
            central
        )

    def _create_mode_card(
        self,
        title: str,
        description: str,
        button_text: str,
        callback,
    ) -> QFrame:
        """Create one reusable workspace-selection card."""
        card = QFrame()

        card.setFrameShape(
            QFrame.Shape.StyledPanel
        )

        card.setStyleSheet(
            """
            QFrame {
                background-color: #282D37;
                border: 1px solid #343B48;
                border-radius: 8px;
            }

            QFrame:hover {
                background-color: #2E3440;
                border: 1px solid #60A5FA;
            }

            QPushButton {
                min-height: 38px;
                font-size: 14px;
                font-weight: bold;
                background-color: #3B82F6;
                color: #FFFFFF;
                border: 1px solid #3B82F6;
            }

            QPushButton:hover {
                background-color: #2563EB;
                border-color: #2563EB;
            }
            """
        )

        layout = QVBoxLayout(
            card
        )

        layout.setContentsMargins(
            25,
            25,
            25,
            25,
        )

        layout.setSpacing(15)

        title_label = QLabel(
            title
        )

        title_label.setStyleSheet(
            """
            QLabel {
                font-size: 19px;
                font-weight: bold;
                color: #60A5FA;
                border: none;
                background: transparent;
            }
            """
        )

        title_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        description_label = QLabel(
            description
        )

        description_label.setWordWrap(
            True
        )

        description_label.setStyleSheet(
            """
            QLabel {
                font-size: 13px;
                color: #9CA3AF;
                border: none;
                background: transparent;
            }
            """
        )

        description_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        button = QPushButton(
            button_text
        )

        button.clicked.connect(
            callback
        )

        layout.addWidget(
            title_label
        )

        layout.addWidget(
            description_label
        )

        layout.addStretch()

        layout.addWidget(
            button
        )

        return card

    def open_one_d_plotter(self):
        """Open the new 1D Plotter workbench."""
        from .one_d_window import OneDWindow

        if self.one_d_window is not None:
            self._show_window(
                self.one_d_window
            )

            return

        button = self.sender()

        if button is not None:
            button.setEnabled(
                False
            )

        busy_dialog = show_busy_dialog(
            self,
            "Opening 1D Plotter...",
        )

        busy_dialog.show()

        QApplication.processEvents()

        try:
            self.one_d_window = OneDWindow(
                parent=self
            )

            self._show_window(
                self.one_d_window
            )

        except Exception as exc:
            self.one_d_window = None

            show_error_dialog(
                self,
                "1D Plotter Failed to Open",
                str(exc),
            )

        finally:
            busy_dialog.close()
            busy_dialog.deleteLater()

            if button is not None:
                button.setEnabled(
                    True
                )

    def open_two_d_plotter(self):
        """Open the existing 2D Spectral Map Plotter."""
        from .main_window import MainWindow

        if self.two_d_window is not None:
            self._show_window(
                self.two_d_window
            )

            return

        button = self.sender()

        if button is not None:
            button.setEnabled(
                False
            )

        busy_dialog = show_busy_dialog(
            self,
            "Opening 2D Plotter...",
        )

        busy_dialog.show()

        QApplication.processEvents()

        try:
            self.two_d_window = MainWindow(
                parent=self
            )

            self._show_window(
                self.two_d_window
            )

        except Exception as exc:
            self.two_d_window = None

            show_error_dialog(
                self,
                "2D Plotter Failed to Open",
                str(exc),
            )

        finally:
            busy_dialog.close()
            busy_dialog.deleteLater()

            if button is not None:
                button.setEnabled(
                    True
                )

    @staticmethod
    def _show_window(window):
        """Show, raise, and activate an analysis workspace."""
        window.show()

        window.raise_()

        window.activateWindow()