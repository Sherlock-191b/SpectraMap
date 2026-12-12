# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""App-wide fix for spin boxes whose text area covers the up button.

The text field is drawn over part of the up/down buttons in the dark theme.
This filter shows a normal arrow over the buttons and passes clicks there
on to the spin box, so both arrows work.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QLineEdit,
    QStyle,
    QStyleOptionSpinBox,
)

_WATCHED = (
    QEvent.Type.Enter,
    QEvent.Type.MouseMove,
    QEvent.Type.MouseButtonPress,
    QEvent.Type.MouseButtonDblClick,
    QEvent.Type.MouseButtonRelease,
)


class SpinBoxCursorFilter(QObject):
    """Arrow cursor over the buttons, and working clicks on them."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self._forwarding = None

    def eventFilter(self, watched, event):
        kind = event.type()

        if kind not in _WATCHED:
            return False

        if not isinstance(watched, QLineEdit):
            return False

        spin = watched.parent()

        if not isinstance(spin, QAbstractSpinBox):
            return False

        if kind == QEvent.Type.Enter:
            watched.setMouseTracking(True)
            spin.setMouseTracking(True)
            return False

        if self._forwarding is spin:
            self._forward(spin, watched, event)

            if kind == QEvent.Type.MouseButtonRelease:
                self._forwarding = None

            return True

        point = watched.mapTo(spin, event.position().toPoint())
        over_buttons = self._over_buttons(spin, point)

        if kind in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonDblClick,
        ):
            if over_buttons and event.button() == Qt.MouseButton.LeftButton:
                self._forwarding = spin
                self._forward(spin, watched, event)
                return True

            return False

        if kind == QEvent.Type.MouseMove:
            shape = (
                Qt.CursorShape.ArrowCursor
                if over_buttons
                else Qt.CursorShape.IBeamCursor
            )

            if watched.cursor().shape() != shape:
                watched.setCursor(shape)

        return False

    @staticmethod
    def _forward(spin, line, event) -> None:
        """Send a copy of a line-edit mouse event to the spin box."""
        point = line.mapTo(spin, event.position().toPoint())

        forwarded = QMouseEvent(
            event.type(),
            QPointF(point),
            event.globalPosition(),
            event.button(),
            event.buttons(),
            event.modifiers(),
        )

        QApplication.sendEvent(spin, forwarded)

    @staticmethod
    def _over_buttons(spin: QAbstractSpinBox, point) -> bool:
        option = QStyleOptionSpinBox()
        option.initFrom(spin)
        option.rect = spin.rect()
        option.frame = spin.hasFrame()
        option.buttonSymbols = spin.buttonSymbols()
        option.subControls = QStyle.SubControl.SC_All

        style = spin.style()

        for sub_control in (
            QStyle.SubControl.SC_SpinBoxUp,
            QStyle.SubControl.SC_SpinBoxDown,
        ):
            rect = style.subControlRect(
                QStyle.ComplexControl.CC_SpinBox,
                option,
                sub_control,
                spin,
            )

            if rect.contains(point):
                return True

        return False


def install_spin_cursor_fix(application) -> None:
    """Install the filter once on the QApplication."""
    cursor_filter = SpinBoxCursorFilter(application)
    application.installEventFilter(cursor_filter)
    application._spin_cursor_filter = cursor_filter