# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Figures of a 1D analysis and their export."""

import numpy as np
import pytest

from spectramap.core.errors import ExportError
from spectramap.core.one_d_models import OneDAnalysisState
from spectramap.workflows import one_d as workflow
from spectramap.workflows.plots import _view, build_fit_figure


@pytest.fixture
def write_spectrum(tmp_path, make_spectrum):
    def write(baseline=0.0):
        x, y = make_spectrum(
            [("lorentzian", 50.0, 6.0, 100.0)], x_min=0.0, x_max=100.0, points=1001,
            baseline=baseline, noise=0.3, seed=1,
        )
        path = tmp_path / "demo spectrum.csv"
        np.savetxt(path, np.column_stack([x, y]), delimiter=",", header="shift,intensity", comments="")

        return path

    return write


def labels(figure):
    return figure.axes[0].get_legend_handles_labels()[1]


class TestFitFigure:
    def test_a_fit_gives_two_panels_zoomed_to_the_roi(self, write_spectrum):
        figure = build_fit_figure(workflow.analyze_file(write_spectrum(), roi=(40, 60)))

        assert len(figure.axes) == 2
        assert labels(figure)[:2] == ["Data", "Total fit"] and "Peak 1" in labels(figure)
        assert figure.axes[0].get_xlim() == pytest.approx((38.0, 62.0))
        assert figure.axes[0].get_title() == "demo spectrum" and figure.axes[1].get_ylabel() == "Residual"

    def test_a_custom_title_is_used(self, write_spectrum):
        figure = build_fit_figure(workflow.analyze_file(write_spectrum(), roi=(40, 60)), "My title")

        assert figure.axes[0].get_title() == "My title"

    def test_raw_data_are_drawn_when_raw_data_were_fitted(self, write_spectrum):
        state = workflow.analyze_file(
            write_spectrum(5.0), roi=(30, 70), baseline_method="Linear", fit_data_source=workflow.FIT_SOURCE_RAW
        )

        assert np.allclose(build_fit_figure(state).axes[0].lines[0].get_ydata(), state.dataset.y_values)

    def test_corrected_data_are_drawn_when_corrected_data_were_fitted(self, write_spectrum):
        state = workflow.analyze_file(write_spectrum(5.0), roi=(30, 70), baseline_method="Linear")

        assert np.allclose(build_fit_figure(state).axes[0].lines[0].get_ydata(), state.baseline_result.corrected_values)


class TestWithoutAFit:
    def test_only_the_data_are_drawn(self, write_spectrum):
        figure = build_fit_figure(workflow.analyze_file(write_spectrum(), peak_count=None))

        assert len(figure.axes) == 1 and labels(figure) == ["Data"]

    def test_the_baseline_is_drawn_when_there_is_one(self, write_spectrum):
        state = workflow.analyze_file(write_spectrum(5.0), baseline_method="Linear", peak_count=None)

        assert labels(build_fit_figure(state)) == ["Data", "Baseline"]

    def test_a_state_without_a_dataset_is_rejected(self):
        with pytest.raises(ValueError, match="no dataset"):
            build_fit_figure(OneDAnalysisState())

    def test_constant_data_still_give_a_valid_range(self):
        _, y_limits = _view(np.arange(5.0), np.ones(5), None)

        assert y_limits[1] > y_limits[0]


class TestFigureExport:
    def test_a_figure_is_written_with_the_other_results(self, write_spectrum, tmp_path):
        state = workflow.analyze_file(write_spectrum(), roi=(40, 60))

        paths = workflow.export_results(state, tmp_path / "out", figure_format="png", dpi=72)

        assert paths["figure"].name == "demo_spectrum_fit.png" and paths["figure"].stat().st_size > 0

    def test_the_format_may_have_a_dot_and_capitals(self, write_spectrum, tmp_path):
        state = workflow.analyze_file(write_spectrum(), roi=(40, 60))

        paths = workflow.export_results(state, tmp_path / "out", figure_format=".PDF", dpi=72)

        assert paths["figure"].name == "demo_spectrum_fit.pdf"

    def test_an_unsupported_format_is_an_error(self, write_spectrum, tmp_path):
        state = workflow.analyze_file(write_spectrum(), roi=(40, 60))

        with pytest.raises(ExportError):
            workflow.export_results(state, tmp_path / "out", figure_format="notaformat")
