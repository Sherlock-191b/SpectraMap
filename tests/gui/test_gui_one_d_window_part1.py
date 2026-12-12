# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D window, first part: construction, signal wiring, single-column reading, the import paths and set_dataset."""

from functools import reduce
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from spectramap.core.constants import DUPLICATE_X_AVERAGE, DUPLICATE_X_ERROR
from spectramap.core.errors import DuplicateXError
from spectramap.core.one_d_history import OneDHistoryManager
from spectramap.data.one_d_loader import create_one_d_dataset_from_arrays as real_create
from spectramap.gui import one_d_window as module
from spectramap.gui.one_d_window import OneDWindow

pytestmark = pytest.mark.gui


def duplicate_error(message):
    error = DuplicateXError.__new__(DuplicateXError)
    Exception.__init__(error, message)

    return error


def make_dataset(n=11, name="demo"):
    x = np.linspace(100.0, 200.0, n)

    return real_create(
        x_values=x, y_values=x * 2.0, dataset_name=name, x_label="X", y_label="Y", source_path="demo.csv", metadata={},
        duplicate_policy=DUPLICATE_X_ERROR,
    )


class FakeFileDialog:
    answers = []
    calls = []

    @staticmethod
    def getOpenFileName(parent, title, directory, file_filter):
        FakeFileDialog.calls.append((title, file_filter))

        return FakeFileDialog.answers.pop(0), ""


class FakeInputDialog:
    answers = []
    calls = []

    @staticmethod
    def getItem(parent, title, label, items, current, editable):
        FakeInputDialog.calls.append((title, label, list(items), current, editable))

        return FakeInputDialog.answers.pop(0)


class FakeMessageBox:
    Icon = QMessageBox.Icon
    ButtonRole = QMessageBox.ButtonRole
    StandardButton = QMessageBox.StandardButton
    average = True
    instances = []

    def __init__(self, parent=None):
        self.title = self.text = self.icon = self.average_button = None
        self.button_texts = []
        FakeMessageBox.instances.append(self)

    def setIcon(self, icon):
        self.icon = icon

    def setWindowTitle(self, title):
        self.title = title

    def setText(self, text):
        self.text = text

    def addButton(self, first, role=None):
        if isinstance(first, str):
            self.button_texts.append(first)
            self.average_button = object()

            return self.average_button

        return first

    def exec(self):
        return 0

    def clickedButton(self):
        return self.average_button if FakeMessageBox.average else None


class FakePasteDialog:
    accepted = True
    x_values = [1.0, 2.0, 3.0]
    y_values = [10.0, 20.0, 30.0]

    def __init__(self, parent=None):
        self.parent = parent

    def exec(self):
        return FakePasteDialog.accepted


@pytest.fixture
def window(qtbot):
    widget = OneDWindow()
    qtbot.addWidget(widget)

    return widget


@pytest.fixture
def dialogs(monkeypatch):
    FakeFileDialog.answers, FakeFileDialog.calls = [], []
    FakeInputDialog.answers, FakeInputDialog.calls = [], []
    FakeMessageBox.average, FakeMessageBox.instances = True, []
    FakePasteDialog.accepted = True
    FakePasteDialog.x_values, FakePasteDialog.y_values = [1.0, 2.0, 3.0], [10.0, 20.0, 30.0]
    errors = []
    monkeypatch.setattr(module, "QFileDialog", FakeFileDialog)
    monkeypatch.setattr(module, "QInputDialog", FakeInputDialog)
    monkeypatch.setattr(module, "QMessageBox", FakeMessageBox)
    monkeypatch.setattr(module, "PasteDataDialog", FakePasteDialog)
    monkeypatch.setattr(module, "show_error_dialog", lambda parent, title, message: errors.append((title, message)))

    return SimpleNamespace(files=FakeFileDialog, inputs=FakeInputDialog, boxes=FakeMessageBox, errors=errors)


def write_values(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")

    return path


WIRED = [
    ("controls.import_requested", (), "import_data", ()),
    ("controls.separate_xy_import_requested", (), "import_separate_x_y", ()),
    ("controls.paste_data_requested", (), "import_pasted_data", ()),
    ("controls.fit_seed_fill_requested", ({"model_name": "m"},), "fill_roi_fit_seeds", ({"model_name": "m"},)),
    ("controls.fit_pick_toggled", (True,), "_on_fit_pick_toggled", (True,)),
    ("controls.export_data_requested", (), "export_raw_data", ()),
    ("controls.export_figure_requested", (), "export_figure", ()),
    ("controls.roi_bounds_changed", (1.0, 2.0), "set_roi", (1.0, 2.0)),
    ("controls.clear_roi_requested", (), "clear_roi", ()),
    ("controls.baseline_preview_requested", ({"method": "ALS"},), "preview_baseline", ({"method": "ALS"},)),
    ("controls.baseline_apply_requested", ({"method": "ALS"},), "apply_baseline", ({"method": "ALS"},)),
    ("controls.baseline_reset_requested", (), "reset_baseline", ()),
    ("controls.detect_peaks_requested", ({"scope": "Full Dataset"},), "run_peak_detection", ({"scope": "Full Dataset"},)),
    ("controls.run_fit_requested", ({"peak_count": 2},), "run_roi_fit", ({"peak_count": 2},)),
    ("controls.clear_fit_requested", (), "clear_roi_fit", ()),
    ("controls.open_deconvolution_requested", (), "open_deconvolution_workbench", ()),
    ("controls.clear_peaks_requested", (), "clear_detected_peaks", ()),
    ("controls.export_peaks_requested", (), "export_detected_peaks", ()),
    ("history_toggle_button.toggled", (True,), "toggle_history_panel", (True,)),
    ("history_panel.undo_requested", (), "undo_action", ()),
    ("history_panel.redo_requested", (), "redo_action", ()),
]


class TestConstruction:
    def test_the_initial_state(self, window):
        assert window.windowTitle() == "1D Plotter"
        assert window.current_dataset is None and window.analysis_state is None
        assert window.fit_results_window is None and window.deconvolution_window is None
        assert isinstance(window.history_manager, OneDHistoryManager)

    def test_the_layout_puts_the_controls_beside_the_plot(self, window):
        assert window.main_splitter.widget(0) is window.controls_scroll_area and window.main_splitter.widget(1) is window.plot_panel
        assert window.main_splitter.orientation() == Qt.Orientation.Horizontal and not window.main_splitter.childrenCollapsible()
        assert window.controls_scroll_area.widget() is window.controls and window.controls_scroll_area.widgetResizable()
        assert window.controls_scroll_area.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        assert window.controls_scroll_area.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded

    def test_the_history_panel_starts_collapsed(self, window):
        assert window.history_toggle_button.isCheckable() and not window.history_toggle_button.isChecked()
        assert "Workflow History" in window.history_toggle_button.text() and window.history_panel.isHidden()
        assert window.history_container.minimumHeight() == 36 and window.history_container.maximumHeight() == 36

    def test_the_canvas_is_wired_to_the_toolbar_and_fill_settings(self, window):
        assert window.canvas.view_hook == window.plot_toolbar.reapply_view
        assert window.canvas.fill_settings == window.controls.fill_controls.settings()

    @pytest.mark.parametrize("path, emit_args, method, expected", WIRED)
    def test_every_panel_signal_reaches_its_action(self, qtbot, monkeypatch, path, emit_args, method, expected):
        calls = []
        monkeypatch.setattr(OneDWindow, method, lambda self, *args: calls.append(args))
        widget = OneDWindow()
        qtbot.addWidget(widget)

        reduce(getattr, path.split("."), widget).emit(*emit_args)

        assert calls == [expected]

    def test_the_seeding_mode_updates_the_pick_availability(self, qtbot, monkeypatch):
        calls = []
        monkeypatch.setattr(OneDWindow, "_update_fit_pick_availability", lambda self, text: calls.append(text))
        widget = OneDWindow()
        qtbot.addWidget(widget)

        widget.controls.fit_seeding_combo.setCurrentText("Manual")

        assert calls == ["Manual"]


class TestReadingSingleColumns:
    def read(self, window, tmp_path, text, name="x.txt"):
        return window._read_single_numeric_column(write_values(tmp_path, name, text))

    def test_one_value_per_line(self, window, tmp_path):
        assert self.read(window, tmp_path, "1\n2.5\n3e2\n").tolist() == [1.0, 2.5, 300.0]

    def test_comments_blank_lines_and_separators_are_skipped(self, window, tmp_path):
        text = "# header\n\n1.5  # first\n2.5,\n3.5;\n  4.5\t\n"

        assert self.read(window, tmp_path, text).tolist() == [1.5, 2.5, 3.5, 4.5]

    def test_lines_with_only_separators_are_skipped(self, window, tmp_path):
        assert self.read(window, tmp_path, "1\n,\n;\n2\n").tolist() == [1.0, 2.0]

    def test_a_one_word_title_line_before_the_data_is_skipped(self, window, tmp_path):
        assert self.read(window, tmp_path, "Intensity\n1\n2\n").tolist() == [1.0, 2.0]

    def test_a_byte_order_mark_is_ignored(self, window, tmp_path):
        assert self.read(window, tmp_path, "\ufeff1\n2\n").tolist() == [1.0, 2.0]

    def test_two_values_on_a_line_are_rejected(self, window, tmp_path):
        with pytest.raises(ValueError, match=r"x\.txt, line 2: expected one numeric value per line\."):
            self.read(window, tmp_path, "1\n2 3\n")

    def test_text_after_the_first_value_is_rejected(self, window, tmp_path):
        with pytest.raises(ValueError, match=r"line 2: 'abc' is not numeric\."):
            self.read(window, tmp_path, "1\nabc\n2\n")

    @pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
    def test_non_finite_values_are_rejected(self, window, tmp_path, bad):
        with pytest.raises(ValueError, match=r"line 2: value must be finite\."):
            self.read(window, tmp_path, f"1\n{bad}\n")

    def test_a_single_value_is_not_enough(self, window, tmp_path):
        with pytest.raises(ValueError, match="contains only 1 numeric value. At least two values are required"):
            self.read(window, tmp_path, "5\n")

    def test_a_file_without_numbers_is_not_enough(self, window, tmp_path):
        with pytest.raises(ValueError, match="contains only 0 numeric value"):
            self.read(window, tmp_path, "# nothing here\n")

    def test_a_file_that_is_not_utf8_is_reported(self, window, tmp_path):
        path = tmp_path / "x.txt"
        path.write_bytes(b"1\n\xff\xfe\n")

        with pytest.raises(ValueError, match=r"Could not decode x\.txt as a UTF-8 text data file"):
            window._read_single_numeric_column(path)

    @pytest.mark.parametrize("suffix", [".xlsx", ".xls", ".xlsm"])
    def test_excel_files_use_their_only_numeric_column(self, window, monkeypatch, suffix):
        monkeypatch.setattr(module.pd, "read_excel", lambda path, header=None: pd.DataFrame([["label", "X"], ["a", 1], ["b", 2], ["c", 3]]))

        assert window._read_single_numeric_column(f"values{suffix}").tolist() == [1.0, 2.0, 3.0]

    def test_excel_files_with_two_numeric_columns_are_rejected(self, window, monkeypatch):
        monkeypatch.setattr(module.pd, "read_excel", lambda path, header=None: pd.DataFrame([[1, 10], [2, 20]]))

        with pytest.raises(ValueError, match=r"values\.xlsx must contain exactly one numeric column"):
            window._read_single_numeric_column("values.xlsx")

    def test_an_empty_excel_sheet_is_rejected(self, window, monkeypatch):
        monkeypatch.setattr(module.pd, "read_excel", lambda path, header=None: pd.DataFrame())

        with pytest.raises(ValueError, match=r"values\.xlsx does not contain any data"):
            window._read_single_numeric_column("values.xlsx")

    def test_a_single_excel_value_is_not_enough(self, window, monkeypatch):
        monkeypatch.setattr(module.pd, "read_excel", lambda path, header=None: pd.DataFrame([[1]]))

        with pytest.raises(ValueError, match="contains only 1 numeric value"):
            window._read_single_numeric_column("values.xlsx")

    def test_infinite_excel_values_are_rejected(self, window, monkeypatch):
        monkeypatch.setattr(module.pd, "read_excel", lambda path, header=None: pd.DataFrame([[1.0], [np.inf]]))

        with pytest.raises(ValueError, match=r"values\.xlsx contains NaN or infinity"):
            window._read_single_numeric_column("values.xlsx")

    def test_a_real_xlsx_file_is_read(self, window, tmp_path):
        path = tmp_path / "x.xlsx"
        pd.DataFrame([["X"], [1.5], [2.5], [3.5]]).to_excel(path, index=False, header=False)

        assert window._read_single_numeric_column(path).tolist() == [1.5, 2.5, 3.5]



class TestDuplicateChoice:
    def test_a_clean_build_is_returned_directly(self, window, dialogs):
        policies = []

        assert window._build_dataset_with_duplicate_choice(lambda policy: policies.append(policy) or "dataset") == "dataset"
        assert policies == [DUPLICATE_X_ERROR] and dialogs.boxes.instances == []

    def build(self, policy):
        if policy == DUPLICATE_X_ERROR:
            raise duplicate_error("X value 5 appears twice")

        return f"built with {policy}"

    def test_averaging_can_be_chosen(self, window, dialogs):
        result = window._build_dataset_with_duplicate_choice(self.build)

        box = dialogs.boxes.instances[0]
        assert result == f"built with {DUPLICATE_X_AVERAGE}" and box.title == "Repeated X Values" and box.text == "X value 5 appears twice"
        assert box.button_texts == ["Average y at repeated x"] and box.icon == QMessageBox.Icon.Warning

    def test_cancelling_gives_no_dataset(self, window, dialogs):
        dialogs.boxes.average = False

        assert window._build_dataset_with_duplicate_choice(self.build) is None

    def test_other_errors_are_not_swallowed(self, window, dialogs):
        def build(policy):
            raise OSError("disk")

        with pytest.raises(OSError):
            window._build_dataset_with_duplicate_choice(build)


class TestSeparateImport:
    @pytest.fixture
    def created(self, monkeypatch, window):
        calls = []
        dataset = make_dataset(name="made")

        def fake(**kwargs):
            calls.append(kwargs)

            if kwargs["duplicate_policy"] == DUPLICATE_X_ERROR and len(set(kwargs["x_values"])) != len(kwargs["x_values"]):
                raise duplicate_error("repeated X")

            return dataset

        monkeypatch.setattr(module, "create_one_d_dataset_from_arrays", fake)
        window.loaded, window.messages = [], []
        monkeypatch.setattr(window, "set_dataset", window.loaded.append)
        monkeypatch.setattr(window, "set_status_message", window.messages.append)

        return SimpleNamespace(calls=calls, dataset=dataset)

    def files(self, dialogs, tmp_path, x_text, y_text):
        x_path = write_values(tmp_path, "xs.txt", x_text)
        y_path = write_values(tmp_path, "ys.txt", y_text)
        dialogs.files.answers = [str(x_path), str(y_path)]

        return x_path, y_path

    def test_cancelling_the_x_file_stops_at_once(self, window, dialogs, created):
        dialogs.files.answers = [""]

        window.import_separate_x_y()

        assert len(dialogs.files.calls) == 1 and dialogs.files.calls[0][0] == "Select X Values File" and created.calls == []

    def test_cancelling_the_y_file_stops(self, window, dialogs, created, tmp_path):
        dialogs.files.answers = [str(write_values(tmp_path, "xs.txt", "1\n2\n")), ""]

        window.import_separate_x_y()

        assert [call[0] for call in dialogs.files.calls] == ["Select X Values File", "Select Y Values File"] and created.calls == []

    def test_the_dialogs_offer_text_and_excel_files(self, window, dialogs, created, tmp_path):
        dialogs.files.answers = [""]

        window.import_separate_x_y()

        file_filter = dialogs.files.calls[0][1]
        assert "*.xlsx" in file_filter and "*.csv" in file_filter and file_filter.endswith("All files (*)")

    def test_the_pairs_are_sorted_by_x_and_loaded(self, window, dialogs, created, tmp_path):
        x_path, y_path = self.files(dialogs, tmp_path, "3\n1\n2\n", "30\n10\n20\n")

        window.import_separate_x_y()

        call = created.calls[0]
        assert call["x_values"].tolist() == [1.0, 2.0, 3.0] and call["y_values"].tolist() == [10.0, 20.0, 30.0]
        assert call["dataset_name"] == "xs_plus_ys" and (call["x_label"], call["y_label"]) == ("X", "Y")
        assert call["source_path"] == str(x_path) and call["metadata"] == {"x_file": str(Path(x_path)), "y_file": str(Path(y_path))}
        assert window.loaded == [created.dataset] and window.messages[-1] == "Loaded separate X/Y data: xs.txt + ys.txt"

    def test_files_of_different_lengths_are_reported(self, window, dialogs, created, tmp_path):
        self.files(dialogs, tmp_path, "1\n2\n3\n", "1\n2\n")

        window.import_separate_x_y()

        title, message = dialogs.errors[0]
        assert title == "Separate X/Y Import Failed" and "same number of numeric values" in message
        assert "X file: 3 values" in message and "Y file: 2 values" in message
        assert window.messages[-1] == "Separate X/Y import failed." and window.loaded == []

    def test_an_unreadable_file_is_reported(self, window, dialogs, created, tmp_path):
        self.files(dialogs, tmp_path, "1\n2\n", "1\nabc\n2\n")

        window.import_separate_x_y()

        assert dialogs.errors[0][0] == "Separate X/Y Import Failed" and "is not numeric" in dialogs.errors[0][1]

    def test_repeated_x_values_can_be_averaged(self, window, dialogs, created, tmp_path):
        self.files(dialogs, tmp_path, "1\n1\n2\n", "1\n3\n5\n")

        window.import_separate_x_y()

        assert [call["duplicate_policy"] for call in created.calls] == [DUPLICATE_X_ERROR, DUPLICATE_X_AVERAGE]
        assert window.loaded == [created.dataset]

    def test_repeated_x_values_can_be_cancelled(self, window, dialogs, created, tmp_path):
        dialogs.boxes.average = False
        self.files(dialogs, tmp_path, "1\n1\n2\n", "1\n3\n5\n")

        window.import_separate_x_y()

        assert window.loaded == [] and window.messages[-1] == "Separate X/Y import cancelled."


class TestSingleFileImport:
    @pytest.fixture
    def tables(self, monkeypatch, window):
        window.loaded_columns, window.messages = [], []
        monkeypatch.setattr(module, "load_table", lambda path: "table")
        monkeypatch.setattr(module, "get_column_names", lambda table: ["a", "b", "c"])
        monkeypatch.setattr(window, "load_selected_columns", lambda *args: window.loaded_columns.append(args))
        monkeypatch.setattr(window, "set_status_message", window.messages.append)

        return window

    def test_no_file_means_nothing_happens(self, tables, dialogs):
        dialogs.files.answers = [""]

        tables.import_data()

        assert tables.loaded_columns == [] and dialogs.inputs.calls == []

    def test_the_x_and_y_columns_are_chosen_in_turn(self, tables, dialogs):
        dialogs.files.answers = ["data.csv"]
        dialogs.inputs.answers = [("a", True), ("c", True)]

        tables.import_data()

        assert dialogs.files.calls[0][0] == "Import 1D X-Y Data" and "*.csv *.txt *.dat *.tsv" in dialogs.files.calls[0][1]
        assert dialogs.inputs.calls == [
            ("Select X Column", "X-axis column:", ["a", "b", "c"], 0, False),
            ("Select Y Column", "Y-axis column:", ["a", "b", "c"], 1, False),
        ]
        assert tables.loaded_columns == [("data.csv", "a", "c")]

    @pytest.mark.parametrize("answers, asked", [([("a", False)], 1), ([("a", True), ("b", False)], 2)])
    def test_cancelling_a_column_choice_stops(self, tables, dialogs, answers, asked):
        dialogs.files.answers = ["data.csv"]
        dialogs.inputs.answers = answers

        tables.import_data()

        assert len(dialogs.inputs.calls) == asked and tables.loaded_columns == []

    def test_a_file_with_one_column_is_reported(self, tables, dialogs, monkeypatch):
        monkeypatch.setattr(module, "get_column_names", lambda table: ["only"])
        dialogs.files.answers = ["data.csv"]

        tables.import_data()

        assert dialogs.errors[0][0] == "1D Data Import Failed" and "at least two columns" in dialogs.errors[0][1]
        assert tables.messages[-1] == "Data import failed." and dialogs.inputs.calls == []

    def test_a_file_that_cannot_be_read_is_reported(self, tables, dialogs, monkeypatch):
        def fail(path):
            raise OSError("unreadable")

        monkeypatch.setattr(module, "load_table", fail)
        dialogs.files.answers = ["data.csv"]

        tables.import_data()

        assert dialogs.errors == [("1D Data Import Failed", "unreadable")] and tables.messages[-1] == "Data import failed."

    def test_two_columns_use_the_second_as_the_default_y(self, tables, dialogs, monkeypatch):
        monkeypatch.setattr(module, "get_column_names", lambda table: ["x", "y"])
        dialogs.files.answers = ["data.csv"]
        dialogs.inputs.answers = [("x", True), ("y", True)]

        tables.import_data()

        assert dialogs.inputs.calls[1][3] == 1


class TestLoadSelectedColumns:
    @pytest.fixture
    def loader(self, monkeypatch, window):
        window.loaded, window.messages, window.policies = [], [], []
        dataset = make_dataset()

        def fake(path, x_column, y_column, duplicate_policy):
            window.policies.append((path, x_column, y_column, duplicate_policy))

            if duplicate_policy == DUPLICATE_X_ERROR and window.has_duplicates:
                raise duplicate_error("repeated")

            return dataset

        window.has_duplicates = False
        monkeypatch.setattr(module, "create_one_d_dataset", fake)
        monkeypatch.setattr(window, "set_dataset", window.loaded.append)
        monkeypatch.setattr(window, "set_status_message", window.messages.append)
        window.made = dataset

        return window

    def test_the_selected_columns_become_the_dataset(self, loader, dialogs):
        loader.load_selected_columns("data.csv", "a", "b")

        assert loader.policies == [("data.csv", "a", "b", DUPLICATE_X_ERROR)] and loader.loaded == [loader.made]

    def test_repeated_x_values_can_be_averaged(self, loader, dialogs):
        loader.has_duplicates = True

        loader.load_selected_columns("data.csv", 0, 1)

        assert [policy[3] for policy in loader.policies] == [DUPLICATE_X_ERROR, DUPLICATE_X_AVERAGE] and loader.loaded == [loader.made]

    def test_cancelling_the_repeated_x_choice_cancels_the_import(self, loader, dialogs):
        loader.has_duplicates = True
        dialogs.boxes.average = False

        loader.load_selected_columns("data.csv", 0, 1)

        assert loader.loaded == [] and loader.messages[-1] == "Data import cancelled."


class TestPasteImport:
    @pytest.fixture
    def pasted(self, monkeypatch, window):
        window.loaded, window.messages = [], []
        monkeypatch.setattr(window, "set_dataset", window.loaded.append)
        monkeypatch.setattr(window, "set_status_message", window.messages.append)

        return window

    def test_cancelling_the_grid_does_nothing(self, pasted, dialogs):
        dialogs.files  # fixture side effects only
        FakePasteDialog.accepted = False

        pasted.import_pasted_data()

        assert pasted.loaded == [] and pasted.messages == []

    def test_pasted_values_become_a_dataset(self, pasted, dialogs):
        pasted.import_pasted_data()

        assert len(pasted.loaded) == 1 and pasted.loaded[0].dataset_name == "pasted_data" and pasted.loaded[0].point_count == 3
        assert pasted.messages[-1] == "Loaded pasted data: 3 values."

    def test_a_failure_is_reported(self, pasted, dialogs, monkeypatch):
        def fail(*args, **kwargs):
            raise ValueError("bad values")

        monkeypatch.setattr(module, "create_one_d_dataset_from_values", fail)

        pasted.import_pasted_data()

        assert dialogs.errors == [("Paste Data Failed", "bad values")] and pasted.messages[-1] == "Paste import failed."

    def test_repeated_x_values_can_be_cancelled(self, pasted, dialogs, monkeypatch):
        def duplicate(*args, **kwargs):
            raise duplicate_error("repeated")

        monkeypatch.setattr(module, "create_one_d_dataset_from_values", duplicate)
        dialogs.boxes.average = False

        pasted.import_pasted_data()

        assert pasted.loaded == [] and pasted.messages[-1] == "Paste import cancelled."


class TestSetDataset:
    def test_a_new_analysis_session_is_started(self, window, monkeypatch):
        events = []
        state_holder = {}
        monkeypatch.setattr(window, "history_manager", SimpleNamespace(
            clear=lambda: events.append("clear"), push_state=lambda state, label: events.append(("push", state, label)),
        ))
        monkeypatch.setattr(window.plot_toolbar, "set_mode", lambda mode: events.append(("mode", mode)))
        monkeypatch.setattr(window.plot_toolbar, "clear_view", lambda: events.append("clear_view"))
        monkeypatch.setattr(window, "apply_analysis_state", lambda state, fit_to_data=False: events.append(("apply", state, fit_to_data)))
        messages = []
        monkeypatch.setattr(window, "set_status_message", messages.append)
        dataset = make_dataset(n=11, name="session")

        window.set_dataset(dataset)

        state = window.analysis_state
        x_min, x_max = dataset.x_range
        assert state.dataset is dataset and window.current_dataset is dataset
        assert state.roi.start == pytest.approx(x_min + 0.1 * (x_max - x_min)) and state.roi.end == pytest.approx(x_min + 0.9 * (x_max - x_min))
        assert state.roi.active is True
        assert events == ["clear", ("push", state, "Imported X-Y dataset"), ("mode", "normal"), "clear_view", ("apply", state, True)]
        assert messages == ["Loaded 11 X-Y data points."]

    def test_a_dataset_can_be_loaded_for_real(self, window):
        dataset = make_dataset(name="real")

        window.set_dataset(dataset)

        assert window.current_dataset is dataset and window.analysis_state.dataset is dataset and window.analysis_state.roi.active is True
