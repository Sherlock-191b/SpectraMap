# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Message boxes, file dialogs and the busy dialog (Qt dialogs are replaced by recorders)."""

from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox

from spectramap.gui import dialogs

pytestmark = pytest.mark.gui

OK = QMessageBox.StandardButton.Ok
CANCEL = QMessageBox.StandardButton.Cancel


def fake_box(answer=OK):
    class FakeBox:
        StandardButton = QMessageBox.StandardButton
        calls = []

        @staticmethod
        def warning(*args):
            FakeBox.calls.append(("warning", args))
            return answer

        @staticmethod
        def question(*args):
            FakeBox.calls.append(("question", args))
            return answer

        @staticmethod
        def critical(*args):
            FakeBox.calls.append(("critical", args))
            return answer

    return FakeBox


def fake_file_dialog(path):
    class FakeFileDialog:
        calls = []

        @staticmethod
        def getSaveFileName(*args):
            FakeFileDialog.calls.append(args)
            return path, ""

    return FakeFileDialog


class TestMessageBoxes:
    @pytest.mark.parametrize("answer, expected", [(OK, True), (CANCEL, False)])
    def test_the_cell_value_warning_returns_whether_the_user_agreed(self, monkeypatch, answer, expected):
        box = fake_box(answer)
        monkeypatch.setattr(dialogs, "QMessageBox", box)

        assert dialogs.show_cell_value_warning("parent") is expected

        kind, args = box.calls[0]
        assert kind == "warning" and args[0] == "parent" and args[1] == "Show values in map cells?"
        assert args[3] == CANCEL | OK and args[4] == CANCEL

    def test_confirming_the_detection_review_returns_the_candidates(self, monkeypatch):
        box = fake_box(OK)
        monkeypatch.setattr(dialogs, "QMessageBox", box)
        candidates = {"header": "a.txt"}

        assert dialogs.show_detection_override_dialog("parent", candidates) is candidates

        kind, args = box.calls[0]
        assert kind == "question" and args[1] == "Review file assignment" and "ambiguous" in args[2]
        assert args[4] == OK

    def test_cancelling_the_detection_review_returns_nothing(self, monkeypatch):
        monkeypatch.setattr(dialogs, "QMessageBox", fake_box(CANCEL))

        assert dialogs.show_detection_override_dialog("parent", {"header": "a.txt"}) is None

    def test_errors_are_shown_as_critical_messages(self, monkeypatch):
        box = fake_box()
        monkeypatch.setattr(dialogs, "QMessageBox", box)

        dialogs.show_error_dialog("parent", "Title", "Something broke")

        assert box.calls == [("critical", ("parent", "Title", "Something broke"))]


class TestSaveDialogs:
    @pytest.mark.parametrize("function, title, pattern", [
        (dialogs.show_save_image_dialog, "Save heat map image", "*.png"),
        (dialogs.show_save_csv_dialog, "Export complete data CSV", "*.csv"),
    ])
    def test_a_chosen_file_is_returned_as_a_path(self, monkeypatch, function, title, pattern):
        dialog = fake_file_dialog("C:/data/output.file")
        monkeypatch.setattr(dialogs, "QFileDialog", dialog)

        assert function("parent") == Path("C:/data/output.file")

        args = dialog.calls[0]
        assert args[0] == "parent" and args[1] == title and pattern in args[3]

    @pytest.mark.parametrize("function", [dialogs.show_save_image_dialog, dialogs.show_save_csv_dialog])
    def test_cancelling_returns_nothing(self, monkeypatch, function):
        monkeypatch.setattr(dialogs, "QFileDialog", fake_file_dialog(""))

        assert function() is None


class TestBusyDialog:
    def test_it_is_an_indeterminate_modal_dialog_without_a_cancel_button(self, qtbot):
        dialog = dialogs.show_busy_dialog(None, 42)
        qtbot.addWidget(dialog)

        assert dialog.labelText() == "42"
        assert dialog.windowTitle() == "Please wait"
        assert (dialog.minimum(), dialog.maximum()) == (0, 0)
        assert dialog.windowModality() == Qt.WindowModality.WindowModal
        assert dialog.minimumDuration() == 0
        assert not dialog.autoClose() and not dialog.autoReset()
        assert dialog.minimumWidth() == 360
