"""Saving figures through a file dialog, and the reserved report-exporter API."""

from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import pytest
from matplotlib.figure import Figure

from spectramap.core.constants import DEFAULT_DPI
from spectramap.core.errors import ExportError
from spectramap.export import image_exporter, one_d_report_exporter
from spectramap.export.image_exporter import _selected_save_path, export_figure


class RecordingFigure:
    def __init__(self, error=None):
        self.calls, self.error = [], error

    def savefig(self, path, **kwargs):
        self.calls.append((path, kwargs))
        if self.error is not None:
            raise self.error


@pytest.fixture
def dialog(monkeypatch):
    state = SimpleNamespace(answer=("", ""), calls=[])

    def fake(*args):
        state.calls.append(args)
        return state.answer

    monkeypatch.setattr(image_exporter.QFileDialog, "getSaveFileName", staticmethod(fake))
    return state


class TestSelectedPath:
    def test_the_chosen_file_is_returned_as_a_path(self, dialog):
        dialog.answer = ("C:/out/map.png", "Images")

        assert _selected_save_path("parent", "Title", "default.png") == Path("C:/out/map.png")
        parent, title, default, filters = dialog.calls[0]
        assert (parent, title, default) == ("parent", "Title", "default.png")
        assert "*.png" in filters and "*.pdf" in filters and "All files" in filters

    def test_cancelling_gives_none(self, dialog):
        assert _selected_save_path(None) is None


class TestExportFigure:
    def test_the_figure_is_saved_with_the_given_resolution(self, dialog):
        dialog.answer = ("out/map.png", "")
        figure = RecordingFigure()

        result = export_figure(figure, None, dpi=123)

        assert result == Path("out/map.png")
        assert figure.calls == [(Path("out/map.png"), {"dpi": 123, "bbox_inches": "tight"})]

    def test_the_default_resolution(self, dialog):
        dialog.answer = ("map.png", "")
        figure = RecordingFigure()

        export_figure(figure)

        assert figure.calls[0][1]["dpi"] == DEFAULT_DPI

    def test_the_dialog_gets_the_title_and_default_name(self, dialog):
        export_figure(RecordingFigure(), "parent", title="Save spectrum", default_name="spec.pdf")

        assert dialog.calls[0][:3] == ("parent", "Save spectrum", "spec.pdf")

    def test_nothing_is_saved_when_the_dialog_is_cancelled(self, dialog):
        figure = RecordingFigure()

        assert export_figure(figure) is None and figure.calls == []

    @pytest.mark.parametrize("error", [OSError("disk full"), ValueError("bad format")])
    def test_save_errors_become_export_errors(self, dialog, error):
        dialog.answer = ("map.png", "")

        with pytest.raises(ExportError, match="Could not save image to map.png") as caught:
            export_figure(RecordingFigure(error))

        assert caught.value.__cause__ is error

    def test_other_errors_are_not_hidden(self, dialog):
        dialog.answer = ("map.png", "")

        with pytest.raises(RuntimeError):
            export_figure(RecordingFigure(RuntimeError("bug")))

    def test_a_real_figure_is_written_to_disk(self, dialog, tmp_path):
        target = tmp_path / "plot.png"
        dialog.answer = (str(target), "")
        figure = Figure()
        figure.subplots().plot([1, 2, 3])

        assert export_figure(figure, dpi=50) == target
        assert target.stat().st_size > 0

    def test_an_unwritable_location_is_reported(self, dialog, tmp_path):
        dialog.answer = (str(tmp_path / "missing" / "plot.png"), "")

        with pytest.raises(ExportError):
            export_figure(Figure())

    def test_an_unknown_file_type_is_reported(self, dialog, tmp_path):
        dialog.answer = (str(tmp_path / "plot.notaformat"), "")

        with pytest.raises(ExportError):
            export_figure(Figure())


class TestReservedReportApi:
    @pytest.mark.parametrize("call", [
        lambda module: module.build_report_data(None, None, None, None),
        lambda module: module.create_report_figure(None),
        lambda module: module.build_report_text({}),
        lambda module: module.export_report_pdf("report.pdf", {}),
        lambda module: module.export_report_html("report.html", {}),
    ])
    def test_every_entry_point_says_it_is_not_implemented_yet(self, call):
        with pytest.raises(NotImplementedError, match="1D"):
            call(one_d_report_exporter)
