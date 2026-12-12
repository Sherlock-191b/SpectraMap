# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""CSV export of 1D data, derived curves and detected peaks."""

import csv
import re
from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.export.one_d_csv_exporter import export_detected_peaks_csv, export_one_d_csv

X = np.linspace(100.0, 200.0, 11)
Y = np.arange(11, dtype=float) ** 2


def make_dataset(x=X, y=Y, **overrides):
    values = dict(
        x_values=x, y_values=y, x_label="Raman shift (1/cm)", y_label="Intensity",
        point_count=len(x), dataset_name="Sample 1", x_range=(float(np.min(x)), float(np.max(x))))
    values.update(overrides)
    return SimpleNamespace(**values)


def make_state(baseline=None, fit=None, roi=None):
    return SimpleNamespace(baseline_result=baseline, fit_result=fit, roi=roi)


def read(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    comments = [line for line in lines if line.startswith("#")]
    rows = list(csv.reader(line for line in lines if not line.startswith("#")))
    return comments, rows[0], rows[1:]


class TestOneDExport:
    def test_raw_data_is_written_with_metadata_and_labels(self, tmp_path):
        path = export_one_d_csv(tmp_path / "scan.csv", make_dataset())

        comments, header, rows = read(path)

        assert header == ["Raman shift (1/cm)", "Intensity"] and len(rows) == 11
        assert [float(v) for v in rows[3]] == [130.0, 9.0]
        assert comments[0] == "# Application: SpectraMap"
        assert "# Dataset: Sample 1" in comments and "# Points: 11" in comments
        assert "# X range: 100 to 200" in comments and "# Columns: Raman shift (1/cm), Intensity" in comments
        assert re.fullmatch(r"# Exported: \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", comments[1])

    def test_the_output_is_a_csv_file_in_a_created_folder(self, tmp_path):
        assert export_one_d_csv(tmp_path / "a" / "b" / "scan.txt", make_dataset()) == tmp_path / "a" / "b" / "scan.csv"
        assert export_one_d_csv(tmp_path / "plain", make_dataset()).name == "plain.csv"
        assert export_one_d_csv(str(tmp_path / "UPPER.CSV"), make_dataset()).name == "UPPER.CSV"
        assert (tmp_path / "a" / "b" / "scan.csv").exists()

    def test_missing_labels_fall_back_to_x_and_y(self, tmp_path):
        path = export_one_d_csv(tmp_path / "s.csv", make_dataset(x_label="", y_label=None))

        assert read(path)[1] == ["X", "Y"]

    def test_a_dataset_is_required(self, tmp_path):
        with pytest.raises(ValueError, match="dataset is required"):
            export_one_d_csv(tmp_path / "s.csv", None)

    def test_unequal_lengths_are_refused(self, tmp_path):
        with pytest.raises(ValueError, match="different lengths"):
            export_one_d_csv(tmp_path / "s.csv", make_dataset(y=Y[:-1]))

    def test_baseline_columns_are_added_when_they_match_the_data(self, tmp_path):
        baseline = SimpleNamespace(baseline_values=np.full(11, 2.0), corrected_values=Y - 2.0)

        path = export_one_d_csv(tmp_path / "s.csv", make_dataset(), make_state(baseline=baseline))

        comments, header, rows = read(path)
        assert header[2:] == ["Estimated Baseline", "Baseline Corrected"]
        assert float(rows[4][2]) == 2.0 and float(rows[4][3]) == 14.0
        assert "# Baseline correction: applied" in comments

    def test_baseline_arrays_of_the_wrong_length_or_missing_are_left_out(self, tmp_path):
        baseline = SimpleNamespace(baseline_values=np.ones(5), corrected_values=None)

        path = export_one_d_csv(tmp_path / "s.csv", make_dataset(), make_state(baseline=baseline))

        assert read(path)[1] == ["Raman shift (1/cm)", "Intensity"]

    def test_fit_columns_keep_the_component_numbering(self, tmp_path):
        fit = SimpleNamespace(total_fitted_curve=Y + 1.0, residual=np.full(11, -1.0),
                              component_curves=[np.ones(11), np.ones(4), np.full(11, 3.0)])

        path = export_one_d_csv(tmp_path / "s.csv", make_dataset(), make_state(fit=fit))

        comments, header, rows = read(path)
        assert header[2:] == ["Total Fit", "Residual", "Peak Component 1", "Peak Component 3"]
        assert float(rows[2][2]) == 5.0 and float(rows[2][5]) == 3.0
        assert "# Fitted peaks: 3" in comments

    def test_a_fit_without_a_total_curve(self, tmp_path):
        fit = SimpleNamespace(total_fitted_curve=None, residual=None, component_curves=[])

        path = export_one_d_csv(tmp_path / "s.csv", make_dataset(), make_state(fit=fit))

        assert read(path)[1] == ["Raman shift (1/cm)", "Intensity"] and "# Fitted peaks: 0" in read(path)[0]

    def test_the_roi_is_reported_only_when_active(self, tmp_path):
        active = make_state(roi=SimpleNamespace(active=True, start=120.0, end=180.5))
        inactive = make_state(roi=SimpleNamespace(active=False, start=1.0, end=2.0))

        assert "# ROI: 120 to 180.5" in read(export_one_d_csv(tmp_path / "a.csv", make_dataset(), active))[0]
        assert not any(line.startswith("# ROI") for line in read(export_one_d_csv(tmp_path / "b.csv", make_dataset(), inactive))[0])
        assert not any(line.startswith("# ROI") for line in read(export_one_d_csv(tmp_path / "c.csv", make_dataset(), make_state()))[0])

    def test_line_breaks_in_metadata_are_flattened(self, tmp_path):
        path = export_one_d_csv(tmp_path / "s.csv", make_dataset(dataset_name="two\nlines"))

        assert "# Dataset: two lines" in read(path)[0]

    def test_values_round_trip_and_non_finite_values_are_written_as_text(self, tmp_path):
        y = Y.copy()
        y[2] = np.nan

        rows = read(export_one_d_csv(tmp_path / "s.csv", make_dataset(y=y)))[2]

        assert float(rows[1][0]) == 110.0 and rows[2][1] == "nan"

    def test_text_is_utf8(self, tmp_path):
        path = export_one_d_csv(tmp_path / "s.csv", make_dataset(x_label="Verschiebung (cm\u207b\u00b9)"))

        assert "cm\u207b\u00b9" in path.read_text(encoding="utf-8")


class TestDetectedPeaksExport:
    PEAKS = [SimpleNamespace(index=5, x_position=150.0, y_position=25.0, prominence=20.0, estimated_fwhm=8.5),
             SimpleNamespace(index=9, x_position=190.0, y_position=81.0, prominence=None, estimated_fwhm=np.nan)]

    def test_peaks_are_numbered_from_one(self, tmp_path):
        comments, header, rows = read(export_detected_peaks_csv(tmp_path / "peaks.csv", self.PEAKS))

        assert comments == [] and header == ["Peak", "Index", "X Position", "Y Position", "Prominence", "Estimated FWHM"]
        assert rows[0] == ["1", "5", "150.0", "25.0", "20.0", "8.5"]
        assert rows[1][:3] == ["2", "9", "190.0"] and rows[1][4:] == ["", "nan"]

    def test_dataset_information_and_the_peak_count_are_added_on_request(self, tmp_path):
        comments, header, rows = read(export_detected_peaks_csv(tmp_path / "peaks.csv", self.PEAKS, make_dataset()))

        assert "# Dataset: Sample 1" in comments and "# Detected peaks: 2" in comments
        assert "# Columns: Peak, Index, X Position, Y Position, Prominence, Estimated FWHM" in comments
        assert len(rows) == 2

    def test_no_peaks_gives_only_the_header(self, tmp_path):
        comments, header, rows = read(export_detected_peaks_csv(tmp_path / "peaks.csv", [], make_dataset()))

        assert rows == [] and "# Detected peaks: 0" in comments

    def test_the_file_name_and_folder(self, tmp_path):
        assert export_detected_peaks_csv(tmp_path / "x" / "peaks", []).name == "peaks.csv"
        assert export_detected_peaks_csv(tmp_path / "y" / "peaks.dat", []) == tmp_path / "y" / "peaks.csv"
