# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The start window: workspace cards, lazy opening of the 1D and 2D windows, error handling."""

import sys
import types

import pytest
from PySide6.QtWidgets import QLabel, QPushButton

from spectramap.gui import mode_selector_window as module
from spectramap.gui.mode_selector_window import ModeSelectorWindow
from spectramap import __version__

pytestmark = pytest.mark.gui


class FakeBusy:
    instances = []

    def __init__(self, parent, message):
        self.message = message
        self.calls = []
        FakeBusy.instances.append(self)

    def show(self):
        self.calls.append("show")

    def close(self):
        self.calls.append("close")

    def deleteLater(self):
        self.calls.append("deleteLater")


def make_window_class(fail=False):
    class FakeWorkspace:
        created = []

        def __init__(self, parent="unset"):
            if fail:
                raise RuntimeError("cannot open")
            self.parent = parent
            self.calls = []
            FakeWorkspace.created.append(self)

        def show(self):
            self.calls.append("show")

        def raise_(self):
            self.calls.append("raise_")

        def activateWindow(self):
            self.calls.append("activateWindow")

    return FakeWorkspace


@pytest.fixture
def selector(qtbot, monkeypatch):
    FakeBusy.instances = []
    errors = []
    monkeypatch.setattr(module, "show_busy_dialog", FakeBusy)
    monkeypatch.setattr(module, "show_error_dialog", lambda *args: errors.append(args))
    window = ModeSelectorWindow()
    qtbot.addWidget(window)
    window.errors = errors
    return window


def install(monkeypatch, module_name, class_name, workspace):
    fake = types.ModuleType(module_name)
    setattr(fake, class_name, workspace)
    monkeypatch.setitem(sys.modules, module_name, fake)


def button(window, text):
    return next(b for b in window.findChildren(QPushButton) if b.text() == text)


class TestLayout:
    def test_title_size_and_state(self, selector):
        assert selector.windowTitle() == "Spectral Plotter and Map Analyzer"
        assert (selector.width(), selector.height()) == (900, 500)
        assert selector.one_d_window is None and selector.two_d_window is None

    def test_both_workspace_cards_are_offered(self, selector):
        texts = {label.text() for label in selector.findChildren(QLabel)}
        buttons = {b.text() for b in selector.findChildren(QPushButton)}

        assert {"1D Plotter", "2D Spectral Map Plotter", f"Version {__version__}  \u2022  Developed by Sanju S Pillai"} <= texts
        assert buttons == {"Open 1D Plotter", "Open 2D Plotter"}


class TestOpeningWorkspaces:
    @pytest.mark.parametrize("module_name, class_name, text, attribute, message", [
        ("spectramap.gui.one_d_window", "OneDWindow", "Open 1D Plotter", "one_d_window", "Opening 1D Plotter..."),
        ("spectramap.gui.main_window", "MainWindow", "Open 2D Plotter", "two_d_window", "Opening 2D Plotter..."),
    ])
    def test_a_click_creates_and_shows_an_independent_window(
        self, selector, monkeypatch, module_name, class_name, text, attribute, message
    ):
        workspace = make_window_class()
        install(monkeypatch, module_name, class_name, workspace)
        opener = button(selector, text)

        opener.click()

        created = getattr(selector, attribute)
        assert created is workspace.created[0] and created.parent is None
        assert created.calls == ["show", "raise_", "activateWindow"]
        assert FakeBusy.instances[0].message == message
        assert FakeBusy.instances[0].calls == ["show", "close", "deleteLater"]
        assert opener.isEnabled() and selector.errors == []

    @pytest.mark.parametrize("module_name, class_name, text, attribute", [
        ("spectramap.gui.one_d_window", "OneDWindow", "Open 1D Plotter", "one_d_window"),
        ("spectramap.gui.main_window", "MainWindow", "Open 2D Plotter", "two_d_window"),
    ])
    def test_a_second_click_shows_the_same_window_again(self, selector, monkeypatch, module_name, class_name, text, attribute):
        workspace = make_window_class()
        install(monkeypatch, module_name, class_name, workspace)
        opener = button(selector, text)

        opener.click()
        opener.click()

        assert len(workspace.created) == 1
        assert workspace.created[0].calls == ["show", "raise_", "activateWindow"] * 2
        assert len(FakeBusy.instances) == 1

    @pytest.mark.parametrize("module_name, class_name, text, attribute, title", [
        ("spectramap.gui.one_d_window", "OneDWindow", "Open 1D Plotter", "one_d_window", "1D Plotter Failed to Open"),
        ("spectramap.gui.main_window", "MainWindow", "Open 2D Plotter", "two_d_window", "2D Plotter Failed to Open"),
    ])
    def test_a_failure_is_reported_and_the_button_is_usable_again(
        self, selector, monkeypatch, module_name, class_name, text, attribute, title
    ):
        install(monkeypatch, module_name, class_name, make_window_class(fail=True))
        opener = button(selector, text)

        opener.click()

        assert getattr(selector, attribute) is None
        assert selector.errors == [(selector, title, "cannot open")]
        assert opener.isEnabled()
        assert FakeBusy.instances[0].calls == ["show", "close", "deleteLater"]

    def test_opening_without_a_button_still_works(self, selector, monkeypatch):
        workspace = make_window_class()
        install(monkeypatch, "spectramap.gui.one_d_window", "OneDWindow", workspace)

        selector.open_one_d_plotter()

        assert selector.one_d_window is workspace.created[0]

    def test_show_window_raises_and_activates(self):
        workspace = make_window_class()()

        ModeSelectorWindow._show_window(workspace)

        assert workspace.calls == ["show", "raise_", "activateWindow"]
