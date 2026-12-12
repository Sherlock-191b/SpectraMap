# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Tests for the application start-up module."""

import ctypes
import logging
import runpy
import sys
from types import SimpleNamespace

import pytest

from spectramap import app


class FakeMessageBox:
    created = []
    critical_calls = []

    class Icon:
        Critical = "critical"

    def __init__(self, icon, title, text):
        self.icon = icon
        self.title = title
        self.text = text
        self.executed = False
        FakeMessageBox.created.append(self)

    def exec(self):
        self.executed = True
        return 0

    @staticmethod
    def critical(parent, title, text):
        FakeMessageBox.critical_calls.append((parent, title, text))


class FakeApplication:
    instances = []
    current = None

    def __init__(self, argv):
        self.argv = argv
        self.name = None
        self.organization = None
        self.icon = None
        FakeApplication.instances.append(self)

    @staticmethod
    def instance():
        return FakeApplication.current

    def setApplicationName(self, name):
        self.name = name

    def setOrganizationName(self, name):
        self.organization = name

    def setWindowIcon(self, icon):
        self.icon = icon

    def exec(self):
        return 7


@pytest.fixture
def fakes(monkeypatch):
    FakeMessageBox.created = []
    FakeMessageBox.critical_calls = []
    FakeApplication.instances = []
    FakeApplication.current = object()
    hook_calls = []

    monkeypatch.setattr(app, "QMessageBox", FakeMessageBox)
    monkeypatch.setattr(app, "QApplication", FakeApplication)
    monkeypatch.setattr(app, "_error_dialog_open", False)
    monkeypatch.setattr(sys, "__excepthook__", lambda *args: hook_calls.append(args))
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)

    return SimpleNamespace(hook_calls=hook_calls)


@pytest.fixture
def startup(monkeypatch, fakes):
    state = SimpleNamespace(shown=[], themed=[], cursor=[], logging=[], app_ids=[])

    class FakeSelector:
        def show(self):
            state.shown.append(True)

    monkeypatch.setattr(app, "ModeSelectorWindow", FakeSelector)
    monkeypatch.setattr(app, "apply_lab_dark_theme", state.themed.append)
    monkeypatch.setattr(app, "install_spin_cursor_fix", state.cursor.append)
    monkeypatch.setattr(app, "configure_logging", lambda: state.logging.append(True))
    monkeypatch.setattr(app, "set_windows_app_id", lambda *args: state.app_ids.append(True))
    monkeypatch.setattr(app, "QIcon", lambda path: ("icon", path))

    return state


def _captured_exception():
    try:
        raise ValueError("bad value")
    except ValueError:
        return sys.exc_info()


def test_packaged_icon_exists():
    assert app.ICON_PATH.is_file()


def test_configure_logging_writes_to_a_rotating_file(tmp_path, monkeypatch):
    log_file = tmp_path / "logs" / "spectramap.log"
    monkeypatch.setattr(app, "LOG_DIRECTORY", log_file.parent)
    monkeypatch.setattr(app, "LOG_FILE", log_file)

    root = logging.getLogger()
    before = list(root.handlers)
    level = root.level

    try:
        app.configure_logging()
        added = [handler for handler in root.handlers if handler not in before]

        assert len(added) == 1

        logging.getLogger("spectramap.test").info("hello log")
        added[0].flush()

        assert "hello log" in log_file.read_text(encoding="utf-8")
    finally:
        for handler in list(root.handlers):
            if handler not in before:
                root.removeHandler(handler)
                handler.close()

        root.setLevel(level)


def test_configure_logging_falls_back_when_folder_is_unwritable(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a folder", encoding="utf-8")
    calls = []

    monkeypatch.setattr(app, "LOG_DIRECTORY", blocker / "logs")
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: calls.append(kwargs))

    app.configure_logging()

    assert calls == [{"level": logging.INFO}]


def test_windows_app_id_is_set_on_windows(monkeypatch):
    calls = []
    shell32 = SimpleNamespace(SetCurrentProcessExplicitAppUserModelID=calls.append)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(shell32=shell32), raising=False)

    app.set_windows_app_id("win32")

    assert calls == [app.APP_USER_MODEL_ID]


def test_windows_app_id_failure_is_ignored(monkeypatch):
    def refuse(_identifier):
        raise OSError("refused")

    shell32 = SimpleNamespace(SetCurrentProcessExplicitAppUserModelID=refuse)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(shell32=shell32), raising=False)

    app.set_windows_app_id("win32")


def test_windows_app_id_is_skipped_on_other_platforms(monkeypatch):
    calls = []
    shell32 = SimpleNamespace(SetCurrentProcessExplicitAppUserModelID=calls.append)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(shell32=shell32), raising=False)

    app.set_windows_app_id("linux")

    assert calls == []


def test_keyboard_interrupt_goes_to_the_default_hook(fakes):
    app.handle_uncaught_exception(KeyboardInterrupt, KeyboardInterrupt(), None)

    assert len(fakes.hook_calls) == 1
    assert FakeMessageBox.created == []


def test_unexpected_error_is_logged_and_shown_once(fakes, caplog):
    exc_type, exc_value, exc_traceback = _captured_exception()

    with caplog.at_level(logging.ERROR, logger="spectramap"):
        app.handle_uncaught_exception(exc_type, exc_value, exc_traceback)

    box = FakeMessageBox.created[0]

    assert "Unhandled exception" in caplog.text
    assert len(fakes.hook_calls) == 1
    assert box.executed
    assert "bad value" in box.text
    assert str(app.LOG_FILE) in box.text
    assert app._error_dialog_open is False


def test_no_second_dialog_while_one_is_open(fakes, monkeypatch):
    monkeypatch.setattr(app, "_error_dialog_open", True)
    exc_type, exc_value, exc_traceback = _captured_exception()

    app.handle_uncaught_exception(exc_type, exc_value, exc_traceback)

    assert FakeMessageBox.created == []


def test_no_dialog_without_an_application(fakes):
    FakeApplication.current = None
    exc_type, exc_value, exc_traceback = _captured_exception()

    app.handle_uncaught_exception(exc_type, exc_value, exc_traceback)

    assert FakeMessageBox.created == []
    assert len(fakes.hook_calls) == 1


def test_main_starts_the_mode_selector(startup):
    assert app.main(["spectramap"]) == 7

    application = FakeApplication.instances[0]

    assert application.argv == ["spectramap"]
    assert application.name == "SpectraMap"
    assert application.organization == "SpectraMap"
    assert application.icon == ("icon", str(app.ICON_PATH))
    assert startup.shown == [True]
    assert startup.themed == [application]
    assert startup.cursor == [application]
    assert startup.logging == [True]
    assert startup.app_ids == [True]
    assert sys.excepthook is app.handle_uncaught_exception


def test_main_uses_the_process_arguments_by_default(startup):
    assert app.main() == 7
    assert FakeApplication.instances[0].argv == sys.argv


def test_main_skips_a_missing_icon(startup, monkeypatch, tmp_path):
    monkeypatch.setattr(app, "ICON_PATH", tmp_path / "missing.ico")

    assert app.main(["spectramap"]) == 7
    assert FakeApplication.instances[0].icon is None


def test_main_reports_a_startup_failure(startup, monkeypatch):
    def broken_window():
        raise RuntimeError("no display")

    monkeypatch.setattr(app, "ModeSelectorWindow", broken_window)

    assert app.main(["spectramap"]) == 1
    assert FakeMessageBox.critical_calls == [
        (None, "SpectraMap - Startup Failed", "no display")
    ]


def test_module_entry_point_runs_main(monkeypatch):
    monkeypatch.setattr(app, "main", lambda: 3)

    with pytest.raises(SystemExit) as info:
        runpy.run_module("spectramap", run_name="__main__")

    assert info.value.code == 3
