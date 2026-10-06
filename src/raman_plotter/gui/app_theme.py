LAB_DARK_STYLESHEET = """
QMainWindow,
QWidget {
    background-color: #181B20;
    color: #E5E7EB;
    font-family: "Segoe UI", "Inter", "Arial";
    font-size: 10pt;
}

QScrollArea {
    background-color: #20242B;
    border: none;
}

QScrollArea > QWidget > QWidget {
    background-color: #20242B;
}

QFrame {
    border-color: #343B48;
}

QGroupBox {
    background-color: #20242B;
    border: 1px solid #343B48;
    border-radius: 7px;
    margin-top: 12px;
    padding: 10px 8px 8px 8px;
    color: #E5E7EB;
    font-weight: 600;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
    color: #60A5FA;
    background-color: #20242B;
}

QLabel {
    background: transparent;
    color: #E5E7EB;
}

QLabel[muted="true"] {
    color: #9CA3AF;
}

QLineEdit,
QPlainTextEdit,
QTextEdit,
QComboBox,
QSpinBox,
QDoubleSpinBox,
QTableWidget {
    background-color: #282D37;
    color: #E5E7EB;
    border: 1px solid #343B48;
    border-radius: 5px;
    padding: 5px 7px;
    selection-background-color: #3B82F6;
    selection-color: #FFFFFF;
}

QLineEdit:focus,
QPlainTextEdit:focus,
QTextEdit:focus,
QComboBox:focus,
QSpinBox:focus,
QDoubleSpinBox:focus,
QTableWidget:focus {
    border: 1px solid #60A5FA;
}

QLineEdit:disabled,
QPlainTextEdit:disabled,
QTextEdit:disabled,
QComboBox:disabled,
QSpinBox:disabled,
QDoubleSpinBox:disabled {
    background-color: #20242B;
    color: #6B7280;
    border-color: #2E3440;
}

QSpinBox,
QDoubleSpinBox {
    qproperty-cursor: ArrowCursor;
}

QComboBox {
    min-height: 22px;
}

QComboBox::drop-down {
    width: 24px;
    border-left: 1px solid #343B48;
    background-color: #2E3440;
    border-top-right-radius: 5px;
    border-bottom-right-radius: 5px;
}

QComboBox::drop-down:hover {
    background-color: #3B4252;
}

QComboBox QAbstractItemView {
    background-color: #282D37;
    color: #E5E7EB;
    border: 1px solid #343B48;
    selection-background-color: #3B82F6;
    selection-color: #FFFFFF;
}

QPushButton {
    background-color: #2E3440;
    color: #E5E7EB;
    border: 1px solid #343B48;
    border-radius: 5px;
    padding: 7px 10px;
    min-height: 22px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #3B4252;
    border-color: #60A5FA;
}

QPushButton:pressed {
    background-color: #20242B;
}

QPushButton:disabled {
    background-color: #20242B;
    color: #6B7280;
    border-color: #2E3440;
}

QPushButton[primary="true"] {
    background-color: #3B82F6;
    color: #FFFFFF;
    border-color: #3B82F6;
    font-weight: 600;
}

QPushButton[primary="true"]:hover {
    background-color: #2563EB;
    border-color: #2563EB;
}

QPushButton[primary="true"]:pressed {
    background-color: #1D4ED8;
    border-color: #1D4ED8;
}

QPushButton[danger="true"] {
    background-color: #3A252A;
    color: #FCA5A5;
    border-color: #6B3038;
}

QPushButton[danger="true"]:hover {
    background-color: #7F1D1D;
    color: #FFFFFF;
    border-color: #DC2626;
}

QCheckBox {
    color: #E5E7EB;
    spacing: 7px;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border: 1px solid #4B5563;
    border-radius: 3px;
    background-color: #282D37;
}

QCheckBox::indicator:hover {
    border-color: #60A5FA;
}

QCheckBox::indicator:checked {
    background-color: #3B82F6;
    border-color: #60A5FA;
}

QSlider::groove:horizontal {
    height: 5px;
    background-color: #343B48;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    width: 15px;
    margin: -5px 0;
    background-color: #60A5FA;
    border: 1px solid #93C5FD;
    border-radius: 7px;
}

QSlider::handle:horizontal:hover {
    background-color: #3B82F6;
}

QTableWidget {
    gridline-color: #343B48;
    alternate-background-color: #20242B;
}

QTableWidget::item {
    padding: 4px;
}

QTableWidget::item:selected {
    background-color: #3B82F6;
    color: #FFFFFF;
}

QHeaderView::section {
    background-color: #20242B;
    color: #60A5FA;
    border: none;
    border-right: 1px solid #343B48;
    border-bottom: 1px solid #343B48;
    padding: 6px;
    font-weight: 600;
}

QScrollBar:vertical {
    background-color: #20242B;
    width: 12px;
    margin: 0;
}

QScrollBar::handle:vertical {
    background-color: #3B4252;
    min-height: 28px;
    border-radius: 5px;
}

QScrollBar::handle:vertical:hover {
    background-color: #4B5563;
}

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {
    height: 0;
}

QScrollBar:horizontal {
    background-color: #20242B;
    height: 12px;
    margin: 0;
}

QScrollBar::handle:horizontal {
    background-color: #3B4252;
    min-width: 28px;
    border-radius: 5px;
}

QScrollBar::handle:horizontal:hover {
    background-color: #4B5563;
}

QScrollBar::add-line:horizontal,
QScrollBar::sub-line:horizontal {
    width: 0;
}

QToolTip {
    background-color: #282D37;
    color: #E5E7EB;
    border: 1px solid #60A5FA;
    padding: 5px;
    border-radius: 4px;
}

QSplitter::handle {
    background-color: #343B48;
}

QSplitter::handle:hover {
    background-color: #60A5FA;
}
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
)


def apply_lab_dark_theme(application):
    """Apply the shared laboratory dark interface theme."""
    application.setStyleSheet(
        LAB_DARK_STYLESHEET
    )

    for widget in application.allWidgets():
        if isinstance(
            widget,
            QAbstractSpinBox,
        ):
            widget.setCursor(
                Qt.CursorShape.ArrowCursor
            )

def apply_normal_spinbox_cursors(
    root_widget,
):
    """Use the normal arrow cursor over all spin boxes in a widget tree."""
    for widget in root_widget.findChildren(
        QAbstractSpinBox
    ):
        widget.setCursor(
            Qt.CursorShape.ArrowCursor
        )