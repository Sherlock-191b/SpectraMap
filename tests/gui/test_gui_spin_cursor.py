# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The spin-box event filter: arrow cursor over the buttons and working clicks there."""

import pytest
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QLineEdit, QSpinBox, QWidget

from spectramap.gui.spin_cursor import SpinBoxCursorFilter, install_spin_cursor_fix

pytestmark = pytest.mark.gui


@pytest.fixture
def spin(qtbot):
    box = QSpinBox()
    box.setRange(0, 10)
    box.setValue(5)
    box.resize(120, 30)
    qtbot.addWidget(box)
    box.show()
    qtbot.waitExposed(box)
    return box


def button_point(spin):
    return QPoint(spin.width() - 4, spin.height() // 4)


def text_point(spin):
    return QPoint(8, spin.height() // 2)


def in_line(spin, point):
    line = spin.lineEdit()
    return QPointF(point.x() - line.x(), point.y() - line.y())


def mouse(kind, position, button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.NoButton):
    return QMouseEvent(kind, position, position, button, buttons, Qt.KeyboardModifier.NoModifier)


LEFT = Qt.MouseButton.LeftButton


class TestEventFilter:
    def test_unrelated_events_and_objects_are_ignored(self, spin, qtbot):
        event_filter = SpinBoxCursorFilter()
        container = QWidget()
        qtbot.addWidget(container)
        lone_line = QLineEdit(container)

        assert event_filter.eventFilter(QObject(), QEvent(QEvent.Type.Paint)) is False
        assert event_filter.eventFilter(spin, QEvent(QEvent.Type.Enter)) is False
        assert event_filter.eventFilter(lone_line, QEvent(QEvent.Type.Enter)) is False

    def test_entering_the_text_area_turns_on_mouse_tracking(self, spin):
        event_filter = SpinBoxCursorFilter()

        assert event_filter.eventFilter(spin.lineEdit(), QEvent(QEvent.Type.Enter)) is False
        assert spin.hasMouseTracking() and spin.lineEdit().hasMouseTracking()

    def test_the_buttons_are_found_by_position(self, spin):
        assert SpinBoxCursorFilter._over_buttons(spin, button_point(spin)) is True
        assert SpinBoxCursorFilter._over_buttons(spin, text_point(spin)) is False

    def test_the_cursor_is_an_arrow_over_the_buttons_and_a_text_cursor_elsewhere(self, spin):
        event_filter = SpinBoxCursorFilter()
        line = spin.lineEdit()

        moved = mouse(QEvent.Type.MouseMove, in_line(spin, button_point(spin)))
        assert event_filter.eventFilter(line, moved) is False
        assert line.cursor().shape() == Qt.CursorShape.ArrowCursor

        moved = mouse(QEvent.Type.MouseMove, in_line(spin, text_point(spin)))
        assert event_filter.eventFilter(line, moved) is False
        assert line.cursor().shape() == Qt.CursorShape.IBeamCursor

    def test_presses_on_the_text_or_with_other_buttons_are_left_alone(self, spin):
        event_filter = SpinBoxCursorFilter()
        line = spin.lineEdit()

        on_text = mouse(QEvent.Type.MouseButtonPress, in_line(spin, text_point(spin)), LEFT, LEFT)
        right_click = mouse(
            QEvent.Type.MouseButtonPress, in_line(spin, button_point(spin)),
            Qt.MouseButton.RightButton, Qt.MouseButton.RightButton,
        )

        assert event_filter.eventFilter(line, on_text) is False
        assert event_filter.eventFilter(line, right_click) is False
        assert event_filter._forwarding is None

    @pytest.mark.parametrize("press", [QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick])
    def test_a_click_on_the_buttons_is_forwarded_until_the_button_is_released(self, spin, press):
        event_filter = SpinBoxCursorFilter()
        line = spin.lineEdit()
        position = in_line(spin, button_point(spin))

        assert event_filter.eventFilter(line, mouse(press, position, LEFT, LEFT)) is True
        assert event_filter._forwarding is spin

        assert event_filter.eventFilter(line, mouse(QEvent.Type.MouseMove, position, LEFT, LEFT)) is True
        assert event_filter._forwarding is spin

        assert event_filter.eventFilter(line, mouse(QEvent.Type.MouseButtonRelease, position, LEFT)) is True
        assert event_filter._forwarding is None


class TestInstallation:
    def test_the_filter_is_installed_on_the_application_and_kept_alive(self, qapp):
        install_spin_cursor_fix(qapp)

        installed = qapp._spin_cursor_filter

        try:
            assert isinstance(installed, SpinBoxCursorFilter) and installed.parent() is qapp
        finally:
            qapp.removeEventFilter(installed)
