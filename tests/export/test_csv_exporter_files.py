# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Whole-map CSV export (single result map and multi-peak)."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis.peak_evidence import benjamini_hochberg
from spectramap.export import csv_exporter as module
from spectramap.export.csv_exporter import COLUMNS, MULTI_PEAK_COLUMNS, export_complete_csv, export_multi_peak_csv

SHAPE = (2, 3)
REQUIRED = ["peak_position", "peak_amplitude", "peak_intensity", "fwhm", "peak_area", "fit_residual", "r_squared",
            "baseline", "baseline_slope", "baseline_curvature", "detected_peak_position", "initial_fwhm",
            "fit_minimum", "fit_maximum"]
GEOMETRY = SimpleNamespace(pixel_center=lambda row, column: (10.0 * column, 5.0 * row))


@pytest.fixture(autouse=True)
def fixed_geometry(monkeypatch):
    monkeypatch.setattr(module, "MapGeometry", SimpleNamespace(from_metadata=lambda metadata: GEOMETRY))


def make_map(offset=0.0, **extra):
    values = {name: np.arange(6, dtype=float).reshape(SHAPE) + offset + 100.0 * index for index, name in enumerate(REQUIRED)}
    values["fit_status"] = np.full(SHAPE, "valid", dtype=object)
    values.update(extra)
    return SimpleNamespace(**values)


def make_application(**overrides):
    metadata = SimpleNamespace(
        size_x=3, size_y=2, size_graph=20, scan_width=30.0, scan_height=10.0, scan_origin_x=0.0, scan_origin_y=0.0,
        scan_origin_z=0.0, scan_unit="um", x_axis_unit="1/cm", data_unit="counts")
    values = dict(
        spectral_dataset=SimpleNamespace(metadata=metadata), fit_result_map=make_map(), fit_settings={"baseline_type": "Linear"},
        is_calibrated=False, fit_model_name="Gaussian", masked_pixels=None, peak_result_maps=None, peak_labels=[])
    values.update(overrides)
    return SimpleNamespace(**values)


def read(path):
    text = path.read_text(encoding="utf-8-sig")
    lines = text.split("\n")
    comments = [line for line in lines if line.startswith("#")]
    table = list(csv.DictReader(line for line in lines if line and not line.startswith("#")))
    return text, comments, table


class TestCompleteExport:
    def test_one_row_per_pixel_in_row_major_order(self, tmp_path):
        path = export_complete_csv(tmp_path / "map.csv", make_application())

        _, _, table = read(path)

        assert len(table) == 6 and list(table[0]) == COLUMNS
        assert [(r["y_index"], r["x_index"]) for r in table] == [("0", "0"), ("0", "1"), ("0", "2"), ("1", "0"), ("1", "1"), ("1", "2")]
        assert table[4]["peak_position"] == "4.0" and table[4]["x_position"] == "10.0" and table[4]["y_position"] == "5.0"
        assert table[0]["baseline_type"] == "Linear" and table[0]["fit_status"] == "valid"

    def test_the_file_has_a_byte_order_mark_comments_and_a_gap_before_the_table(self, tmp_path):
        path = export_complete_csv(tmp_path / "map.csv", make_application())

        raw = path.read_bytes()
        text, comments, _ = read(path)

        assert raw.startswith(b"\xef\xbb\xbf")
        assert comments[0] == "# 2D Spectral Map Plotter complete fitted-data export"
        assert "# Scan size X: 3" in comments and "# Peak model: Gaussian" in comments
        assert "# peak_polarity: 1 for a peak, -1 for a dip" in comments
        assert "# detection_q_value: false-discovery-rate adjusted p-value over the whole map" in comments
        assert comments[-1] in text and ("\n\n\n" + ",".join(COLUMNS)) in text

    def test_missing_folders_are_created_and_strings_are_accepted(self, tmp_path):
        path = export_complete_csv(str(tmp_path / "deep" / "er" / "map.csv"), make_application())

        assert path == tmp_path / "deep" / "er" / "map.csv" and path.exists()

    def test_calibration_and_mask_states(self, tmp_path):
        mask = np.zeros(SHAPE, bool)
        mask[1, 0] = True

        _, _, table = read(export_complete_csv(tmp_path / "m.csv", make_application(is_calibrated=True, masked_pixels=mask)))

        assert {r["calibration_state"] for r in table} == {"calibrated"}
        assert [r["mask_state"] for r in table] == ["not masked"] * 3 + ["masked", "not masked", "not masked"]

    def test_q_values_are_adjusted_over_the_whole_map(self, tmp_path):
        p_values = np.array([[0.01, 0.04, 0.03], [0.005, 0.5, np.nan]])
        application = make_application(fit_result_map=make_map(detection_p_value=p_values))

        _, _, table = read(export_complete_csv(tmp_path / "m.csv", application))

        expected = benjamini_hochberg(p_values)
        assert float(table[0]["detection_q_value"]) == pytest.approx(expected[0, 0])
        assert float(table[3]["detection_q_value"]) == pytest.approx(expected[1, 0])
        assert table[5]["detection_q_value"] == "" and table[5]["detection_p_value"] == ""

    def test_without_settings_the_baseline_is_unknown(self, tmp_path):
        _, comments, table = read(export_complete_csv(tmp_path / "m.csv", make_application(fit_settings=None)))

        assert table[0]["baseline_type"] == "Unknown" and "# Baseline model: Unknown" in comments

    def test_failed_pixels_are_exported_with_blank_numbers_and_their_message(self, tmp_path):
        result_map = make_map(error_message=np.full(SHAPE, "", dtype=object))
        result_map.fit_status[0, 1] = "fit_failed"
        result_map.peak_position[0, 1] = np.nan
        result_map.error_message[0, 1] = "window too small"

        _, _, table = read(export_complete_csv(tmp_path / "m.csv", make_application(fit_result_map=result_map)))

        assert table[1]["fit_status"] == "fit_failed" and table[1]["peak_position"] == "" and table[1]["review_message"] == "window too small"

    def test_an_unwritable_target_is_reported_with_its_cause(self, tmp_path):
        with pytest.raises(OSError, match="Could not export CSV to") as caught:
            export_complete_csv(tmp_path, make_application())

        assert isinstance(caught.value.__cause__, OSError)


class TestMultiPeakExport:
    def application(self, **overrides):
        maps = [make_map(0.0, baseline_mode="Constant"), make_map(50.0, baseline_mode="Linear")]
        return make_application(peak_result_maps=maps, peak_labels=["Peak A", "Peak B"], **overrides)

    def test_every_peak_gets_its_own_block_of_rows(self, tmp_path):
        _, _, table = read(export_multi_peak_csv(tmp_path / "multi.csv", self.application()))

        assert len(table) == 12 and list(table[0]) == MULTI_PEAK_COLUMNS
        assert [r["peak_index"] for r in table] == ["0"] * 6 + ["1"] * 6
        assert [r["peak_label"] for r in table][::6] == ["Peak A", "Peak B"]
        assert table[0]["peak_position"] == "0.0" and table[6]["peak_position"] == "50.0"
        assert table[11]["y_index"] == "1" and table[11]["x_index"] == "2"

    def test_the_header_comments_describe_the_multi_peak_layout(self, tmp_path):
        text, comments, _ = read(export_multi_peak_csv(tmp_path / "multi.csv", self.application()))

        assert "# peak_index: zero-based index of the peak or component" in comments
        assert "# One row holds one spatial pixel and one fitted peak or component." in comments
        assert "# Baseline model: Constant" in comments
        assert text.count("\n\n\n" + ",".join(MULTI_PEAK_COLUMNS)) == 1

    def test_missing_labels_are_generated_and_extra_ones_ignored(self, tmp_path):
        application = self.application()
        application.peak_labels = ["Only"]
        _, _, short = read(export_multi_peak_csv(tmp_path / "a.csv", application))
        application.peak_labels = ["A", "B", "C", "D"]
        _, _, long = read(export_multi_peak_csv(tmp_path / "b.csv", application))

        assert [r["peak_label"] for r in short][::6] == ["Only", "Peak 2"]
        assert [r["peak_label"] for r in long][::6] == ["A", "B"]

    def test_q_values_are_computed_per_peak_map(self, tmp_path):
        first = np.full(SHAPE, 0.01)
        second = np.full(SHAPE, 0.9)
        application = make_application(
            peak_result_maps=[make_map(detection_p_value=first), make_map(detection_p_value=second)], peak_labels=["A", "B"])

        _, _, table = read(export_multi_peak_csv(tmp_path / "m.csv", application))

        assert float(table[0]["detection_q_value"]) == pytest.approx(0.01) and float(table[6]["detection_q_value"]) == pytest.approx(0.9)

    def test_mask_and_calibration_apply_to_every_peak(self, tmp_path):
        mask = np.zeros(SHAPE, bool)
        mask[0, 2] = True

        _, _, table = read(export_multi_peak_csv(tmp_path / "m.csv", self.application(is_calibrated=True, masked_pixels=mask)))

        assert {r["calibration_state"] for r in table} == {"calibrated"}
        assert [r["mask_state"] for r in table if r["x_index"] == "2" and r["y_index"] == "0"] == ["masked", "masked"]

    @pytest.mark.parametrize("maps", [None, []])
    def test_nothing_to_export(self, tmp_path, maps):
        with pytest.raises(ValueError, match="No multi-peak fitting results"):
            export_multi_peak_csv(tmp_path / "m.csv", make_application(peak_result_maps=maps, peak_labels=[]))

    def test_folders_are_created_and_write_errors_are_reported(self, tmp_path):
        assert export_multi_peak_csv(tmp_path / "x" / "y" / "m.csv", self.application()).exists()

        with pytest.raises(OSError, match="Could not export multi-peak CSV to"):
            export_multi_peak_csv(tmp_path, self.application())
