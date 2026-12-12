# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Peak-table and summary export for 1D fits."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from spectramap import __version__
from spectramap.core.one_d_models import (
    BaselineResult,
    OneDAnalysisState,
    OneDDataset,
    OneDPeakFitResult,
    OneDPeakResult,
)
from spectramap.export import one_d_fit_exporter as exporter
from spectramap.export.one_d_fit_exporter import (
    PEAK_TABLE_COLUMNS,
    build_fit_summary,
    export_fit_summary_json,
    export_peak_table_csv,
    peak_table_rows,
)


def make_state(with_roi=True, with_fit=True, with_baseline=False):
    dataset = OneDDataset(
        x_values=np.linspace(0.0, 10.0, 11),
        y_values=np.arange(11.0),
        dataset_name="demo",
        source_path=Path("data") / "demo.csv",
        x_label="Raman shift",
        y_label="Intensity",
        x_unit="cm-1",
    )
    state = OneDAnalysisState(dataset=dataset)

    if with_roi:
        state.roi.set_bounds(2.0, 8.0)

    if with_baseline:
        state.baseline_result = BaselineResult(
            method="Linear",
            baseline_values=np.zeros(11),
            corrected_values=np.arange(11.0),
            parameters={"scope": "Full Dataset"},
        )

    if with_fit:
        state.fit_result = OneDPeakFitResult(
            model_name="Lorentzian",
            peak_results=[
                OneDPeakResult(
                    peak_number=1, center=1.0, center_error=0.01, height=2.0, height_error=0.02,
                    fwhm=0.5, fwhm_error=0.02, area=1.5, area_error=0.1,
                )
            ],
            fit_status="success",
            r_squared=0.99,
            rss=float("nan"),
            bic=-12.5,
            baseline_mode="Constant",
            peak_direction="Positive only",
            roi_bounds=(2.0, 8.0),
            fit_settings={"count": np.int64(1)},
            warnings=["note"],
        )

    state.add_processing_step("Imported dataset", {"points": 11})

    return state


def read_table(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    comments = [line for line in lines if line.startswith("#")]
    rows = list(csv.DictReader([line for line in lines if not line.startswith("#")]))

    return comments, rows


class TestPeakTable:
    def test_one_row_is_built_per_peak(self):
        rows = peak_table_rows(make_state().fit_result)

        assert len(rows) == 1 and tuple(rows[0]) == PEAK_TABLE_COLUMNS
        assert rows[0]["center"] == 1.0 and rows[0]["mixing"] is None and rows[0]["polarity"] == 1

    def test_the_csv_has_a_commented_header_and_one_row_per_peak(self, tmp_path):
        path = export_peak_table_csv(tmp_path / "nested" / "peaks", make_state())

        comments, rows = read_table(path)

        assert path == tmp_path / "nested" / "peaks.csv"
        assert f"# Application: SpectraMap {__version__}" in comments
        assert "# Dataset: demo" in comments and "# ROI: 2 to 8" in comments
        assert "# Model: Lorentzian" in comments and "# Fit baseline: Constant" in comments
        assert len(rows) == 1 and rows[0]["center"] == "1.0" and rows[0]["mixing"] == ""
        assert float(rows[0]["fwhm_error"]) == 0.02

    def test_the_roi_line_is_left_out_without_an_roi(self, tmp_path):
        comments, _ = read_table(export_peak_table_csv(tmp_path / "p.csv", make_state(with_roi=False)))

        assert not any(line.startswith("# ROI") for line in comments)

    def test_the_dataset_line_is_left_out_without_a_dataset(self, tmp_path):
        state = make_state()
        state.dataset = None

        comments, _ = read_table(export_peak_table_csv(tmp_path / "p.csv", state))

        assert not any(line.startswith("# Dataset") for line in comments)

    @pytest.mark.parametrize("state", [None, OneDAnalysisState()])
    def test_exporting_without_a_fit_is_an_error(self, tmp_path, state):
        with pytest.raises(ValueError, match="no fit result"):
            export_peak_table_csv(tmp_path / "p.csv", state)


class TestSummary:
    def test_a_complete_state_is_summarised(self):
        summary = build_fit_summary(make_state(with_baseline=True))

        assert summary["application"] == {"name": "SpectraMap", "version": __version__}
        assert summary["dataset"]["points"] == 11 and summary["dataset"]["source"].endswith("demo.csv")
        assert summary["dataset"]["x_range"] == [0.0, 10.0] and summary["roi"] == [2.0, 8.0]
        assert summary["baseline"] == {"method": "Linear", "parameters": {"scope": "Full Dataset"}}
        assert summary["fit"]["model"] == "Lorentzian" and summary["fit"]["peak_count"] == 1
        assert summary["fit"]["statistics"]["r_squared"] == 0.99 and summary["fit"]["statistics"]["rss"] is None
        assert summary["fit"]["settings"] == {"count": 1} and summary["fit"]["roi_bounds"] == [2.0, 8.0]
        assert summary["fit"]["warnings"] == ["note"] and summary["fit"]["peaks"][0]["height"] == 2.0
        assert summary["processing_steps"][0]["action"] == "Imported dataset"

    def test_missing_parts_are_none(self):
        summary = build_fit_summary(make_state(with_roi=False, with_fit=False))

        assert summary["roi"] is None and summary["baseline"] is None and summary["fit"] is None

    def test_a_state_without_a_dataset_has_no_dataset_section(self):
        assert build_fit_summary(OneDAnalysisState())["dataset"] is None

    def test_a_dataset_without_a_source_has_none_as_its_source(self):
        state = make_state()
        state.dataset.source_path = None

        assert build_fit_summary(state)["dataset"]["source"] is None

    def test_the_json_file_is_written_and_readable(self, tmp_path):
        path = export_fit_summary_json(tmp_path / "deep" / "summary", make_state())

        content = json.loads(path.read_text(encoding="utf-8"))

        assert path == tmp_path / "deep" / "summary.json" and content["fit"]["statistics"]["bic"] == -12.5


def test_values_are_converted_to_plain_json_content():
    value = {
        "a": np.float64(1.5), "b": np.int64(2), "c": np.bool_(True), "d": np.array([1.0, np.nan]),
        "e": Path("x"), "f": (1, 2), "g": None, 3: "k", "h": float("inf"), "i": True,
    }

    assert exporter._json_safe(value) == {
        "a": 1.5, "b": 2, "c": True, "d": [1.0, None], "e": str(Path("x")), "f": [1, 2],
        "g": None, "3": "k", "h": None, "i": True,
    }
