# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Theme helpers: stylesheet and spin-box cursors (no real widgets needed)."""

from types import SimpleNamespace

import pytest

from spectramap.gui import app_theme


class FakeSpinBox:
    def __init__(self):
        self.cursor = None

    def setCursor(self, cursor):
        self.cursor = cursor


class FakeOtherWidget:
    def __init__(self):
        self.cursor = None

    def setCursor(self, cursor):
        self.cursor = cursor


@pytest.fixture(autouse=True)
def fake_qt(monkeypatch):
    monkeypatch.setattr(app_theme, "QAbstractSpinBox", FakeSpinBox)
    monkeypatch.setattr(app_theme, "Qt", SimpleNamespace(CursorShape=SimpleNamespace(ArrowCursor="ARROW")))


class FakeApplication:
    def __init__(self, widgets):
        self.widgets, self.stylesheet = widgets, None

    def setStyleSheet(self, text):
        self.stylesheet = text

    def allWidgets(self):
        return self.widgets


class TestApplyTheme:
    def test_the_stylesheet_is_applied(self):
        application = FakeApplication([])

        app_theme.apply_lab_dark_theme(application)

        assert application.stylesheet == app_theme.LAB_DARK_STYLESHEET and application.stylesheet

    def test_only_spin_boxes_get_the_arrow_cursor(self):
        spin, other = FakeSpinBox(), FakeOtherWidget()

        app_theme.apply_lab_dark_theme(FakeApplication([spin, other, FakeSpinBox()]))

        assert spin.cursor == "ARROW" and other.cursor is None


class TestSpinBoxCursors:
    def test_every_spin_box_below_the_root_is_updated(self):
        spins = [FakeSpinBox(), FakeSpinBox()]
        asked = []

        def find_children(kind):
            asked.append(kind)
            return spins

        app_theme.apply_normal_spinbox_cursors(SimpleNamespace(findChildren=find_children))

        assert asked == [FakeSpinBox] and [s.cursor for s in spins] == ["ARROW", "ARROW"]

    def test_a_widget_without_spin_boxes(self):
        app_theme.apply_normal_spinbox_cursors(SimpleNamespace(findChildren=lambda kind: []))
