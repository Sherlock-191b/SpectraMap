# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

LAB_DARK_STYLESHEET = """
QMainWindow,
QWidget {
    background-color: #030F4E;
    color: RGBA(255, 255, 255, 225);
    font-family: "Segoe UI", "Inter", "Arial";
    font-size: 10pt;
}

QScrollArea {
    background-color: #013156;
    border: none;
}

QScrollArea > QWidget > QWidget {
    background-color: #013156;
}

QFrame {
    border-color: RGBA(255, 255, 255, 65);
}

QGroupBox {
    background-color: #013156;
    border: 1px solid RGBA(255, 255, 255, 65);
    border-radius: 7px;
    margin-top: 12px;
    padding: 10px 8px 8px 8px;
    color: RGBA(255, 255, 255, 225);
    font-weight: 600;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
    color: #139AB1;
    background-color: #013156;
}

QLabel {
    background: transparent;
    color: RGBA(255, 255, 255, 225);
}

QLabel[muted="true"] {
    color: RGBA(255, 255, 255, 177);
}

QLineEdit,
QPlainTextEdit,
QTextEdit,
QComboBox,
QSpinBox,
QDoubleSpinBox,
QTableWidget {
    background-color: #00297A;
    color: RGBA(255, 255, 255, 225);
    border: 1px solid RGBA(255, 255, 255, 65);
    border-radius: 5px;
    padding: 5px 7px;
    selection-background-color: #02c6f1;
    selection-color: #030F4E;
}

QLineEdit:focus,
QPlainTextEdit:focus,
QTextEdit:focus,
QComboBox:focus,
QSpinBox:focus,
QDoubleSpinBox:focus,
QTableWidget:focus {
    border: 1px solid #139AB1;
}

QLineEdit:disabled,
QPlainTextEdit:disabled,
QTextEdit:disabled,
QComboBox:disabled,
QSpinBox:disabled,
QDoubleSpinBox:disabled {
    background-color: #013156;
    color: RGBA(255, 255, 255, 65);
    border-color: #00297A;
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
    border-left: 1px solid RGBA(255, 255, 255, 65);
    background-color: #00297A;
    border-top-right-radius: 5px;
    border-bottom-right-radius: 5px;
}

QComboBox::drop-down:hover {
    background-color: RGBA(255, 255, 255, 65);
}

QComboBox QAbstractItemView {
    background-color: #00297A;
    color: RGBA(255, 255, 255, 225);
    border: 1px solid RGBA(255, 255, 255, 65);
    selection-background-color: #02c6f1;
    selection-color: #030F4E;
}

QPushButton {
    background-color: #00297A;
    color: RGBA(255, 255, 255, 225);
    border: 1px solid RGBA(255, 255, 255, 65);
    border-radius: 5px;
    padding: 7px 10px;
    min-height: 22px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: RGBA(255, 255, 255, 65);
    border-color: #139AB1;
}

QPushButton:pressed {
    background-color: #013156;
}

QPushButton:disabled {
    background-color: #013156;
    color: RGBA(255, 255, 255, 65);
    border-color: #00297A;
}

QPushButton[primary="true"] {
    background-color: rgba(2, 198, 241, 177);
    color: #030F4E;
    border-color: rgba(2, 198, 241, 177);
    font-weight: 600;
}

QPushButton[primary="true"]:hover {
    background-color: #02C6F1;
    border-color: #02C6F1;
}

QPushButton[primary="true"]:pressed {
    background-color: rgba(2, 198, 241, 177);
    border-color: #02C6F1;
}

QPushButton[danger="true"] {
    background-color: #00297A;
    color: RGBA(255, 255, 255, 225);
    border-color: #E12E00;
}

QPushButton[danger="true"]:hover {
    background-color: #E12E00;
    color: RGBA(255, 255, 255, 225);
    border-color: #02C6F1;
}

QCheckBox {
    color: RGBA(255, 255, 255, 225);
    spacing: 7px;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border: 1px solid RGBA(255, 255, 255, 65);
    border-radius: 3px;
    background-color: #00297A;
}

QCheckBox::indicator:hover {
    border-color: #139AB1;
}

QCheckBox::indicator:checked {
    background-color: #02c6f1;
    border-color: #139AB1;
}

QSlider::groove:horizontal {
    height: 5px;
    background-color: RGBA(255, 255, 255, 65);
    border-radius: 2px;
}

QSlider::handle:horizontal {
    width: 15px;
    margin: -5px 0;
    background-color: #139AB1;
    border: 1px solid #139AB1;
    border-radius: 7px;
}

QSlider::handle:horizontal:hover {
    background-color: #02C6F1;
}

QTableWidget {
    gridline-color: RGBA(255, 255, 255, 65);
    alternate-background-color: #013156;
}

QTableWidget::item {
    padding: 4px;
}

QTableWidget::item:selected {
    background-color: #02c6f1;
    color: #030F4E;
}

QHeaderView::section {
    background-color: #013156;
    color: #139AB1;
    border: none;
    border-right: 1px solid RGBA(255, 255, 255, 65);
    border-bottom: 1px solid RGBA(255, 255, 255, 65);
    padding: 6px;
    font-weight: 600;
}

QScrollBar:vertical {
    background-color: #013156;
    width: 12px;
    margin: 0;
}

QScrollBar::handle:vertical {
    background-color: RGBA(255, 255, 255, 65);
    min-height: 28px;
    border-radius: 5px;
}

QScrollBar::handle:vertical:hover {
    background-color: RGBA(255, 255, 255, 65);
}

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {
    height: 0;
}

QScrollBar:horizontal {
    background-color: #013156;
    height: 12px;
    margin: 0;
}

QScrollBar::handle:horizontal {
    background-color: RGBA(255, 255, 255, 65);
    min-width: 28px;
    border-radius: 5px;
}

QScrollBar::handle:horizontal:hover {
    background-color: RGBA(255, 255, 255, 65);
}

QScrollBar::add-line:horizontal,
QScrollBar::sub-line:horizontal {
    width: 0;
}

QToolTip {
    background-color: #00297A;
    color: RGBA(255, 255, 255, 225);
    border: 1px solid #139AB1;
    padding: 5px;
    border-radius: 4px;
}

QSplitter::handle {
    background-color: RGBA(255, 255, 255, 65);
}

QSplitter::handle:hover {
    background-color: #139AB1;
}
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractSpinBox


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