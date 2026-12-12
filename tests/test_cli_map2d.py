# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The spectramap-cli map2d command."""

import json

import pytest

from spectramap import cli
from spectramap.synthetic import make_tmd_map, write_map_files


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    folder = tmp_path_factory.mktemp("scan")
    paths = write_map_files(make_tmd_map(8, 6, seed=2, drift_amplitude=2.0), folder, stem="scan")

    return folder, paths


def run(argv, capsys):
    code = cli.main(argv)
    captured = capsys.readouterr()

    return code, captured.out, captured.err


CALIBRATION = ["--reference-position", "520.7", "--reference-range", "505", "535"]


class TestMap2d:
    def test_a_folder_is_calibrated_fitted_and_drawn(self, scan, tmp_path, capsys):
        folder, _ = scan
        out_dir = tmp_path / "out"

        code, out, err = run(
            ["map2d", str(folder), "--roi", "390", "420", *CALIBRATION, "--output-dir", str(out_dir),
             "--quantity", "peak_position", "--json"],
            capsys,
        )
        summary = json.loads(out)

        assert code == 0 and summary["calibration"]["valid"] == 48 and summary["fit"]["calibrated"] is True
        assert (out_dir / "scan_header_fit_map.csv").exists() and (out_dir / "scan_header_peak_position.png").exists()

    def test_explicit_files_give_a_text_report(self, scan, tmp_path, capsys):
        _, paths = scan
        out_dir = tmp_path / "out"

        code, out, err = run(
            ["map2d", "--header", str(paths["header"]), "--x-file", str(paths["x"]), "--y-file", str(paths["y"]),
             "--roi", "390", "420", "--peak", "404.5", "--output-dir", str(out_dir), "--stem", "demo"],
            capsys,
        )

        assert code == 0
        assert "Map: 8 x 6 pixels, 521 spectral points" in out and "Calibration: none (raw axis)" in out
        assert "Peak 1:" in out and "Wrote fit_map:" in out
        assert (out_dir / "demo_fit_map.csv").exists() and not list(out_dir.glob("*.png"))

    def test_two_peaks_with_calibration_and_svg_figures(self, scan, tmp_path, capsys):
        folder, _ = scan
        out_dir = tmp_path / "out"

        code, out, err = run(
            ["map2d", str(folder), "--roi", "370", "420", *CALIBRATION, "--peak", "384.5", "--peak", "404.5",
             "--figure-format", "svg", "--output-dir", str(out_dir)],
            capsys,
        )

        assert code == 0 and "Peak 2:" in out and "Wrote multi_peak:" in out and "Calibration: 48 of 48 pixels valid" in out
        assert len(list(out_dir.glob("*.svg"))) == 8


class TestArguments:
    @pytest.mark.parametrize("extra, message", [
        ([], "Give a folder, or all of"),
        (["--header", "h.txt"], "Give a folder, or all of"),
        (["FOLDER", "--header", "h.txt", "--x-file", "x.txt", "--y-file", "y.txt"], "not both"),
        (["FOLDER", "--reference-position", "520.7"], "must be given together"),
        (["FOLDER", "--reference-range", "505", "535"], "must be given together"),
    ])
    def test_inconsistent_inputs_are_reported(self, tmp_path, capsys, extra, message):
        argv = ["map2d", *[str(tmp_path) if item == "FOLDER" else item for item in extra],
                "--roi", "390", "420", "--output-dir", str(tmp_path / "out")]

        code, out, err = run(argv, capsys)

        assert code == 1 and message in err

    def test_a_missing_folder_is_reported(self, tmp_path, capsys):
        code, out, err = run(
            ["map2d", str(tmp_path / "missing"), "--roi", "390", "420", "--output-dir", str(tmp_path / "out")], capsys
        )

        assert code == 1 and "Folder does not exist" in err

    def test_the_region_is_required(self, tmp_path):
        with pytest.raises(SystemExit):
            cli.main(["map2d", str(tmp_path), "--output-dir", str(tmp_path)])


class TestWiring:
    @pytest.fixture
    def calls(self, monkeypatch):
        seen = {}

        def analyze(dataset, roi, **kwargs):
            print("noise from the analysis")
            seen.update(dataset=dataset, roi=roi, analysis=kwargs)

            return "application", "calibration"

        def export(application, output_dir, stem, calibration_map, **kwargs):
            seen.update(export=kwargs, stem=stem, calibration_map=calibration_map)

            return {}

        monkeypatch.setattr(cli, "load_map_folder", lambda folder, ordering: "dataset")
        monkeypatch.setattr(cli, "analyze_map", analyze)
        monkeypatch.setattr(cli, "export_map_results", export)
        monkeypatch.setattr(cli, "build_map_summary", lambda application, calibration: {"ok": True})

        return seen

    def test_json_output_stays_clean_and_stray_prints_go_to_stderr(self, calls, tmp_path, capsys):
        code, out, err = run(["map2d", str(tmp_path), "--roi", "420", "390", "--output-dir", str(tmp_path), "--json"], capsys)

        assert code == 0 and json.loads(out) == {"ok": True} and "noise from the analysis" in err
        assert calls["roi"] == (420.0, 390.0) and calls["analysis"]["peak_positions"] is None
        assert calls["analysis"]["known_reference_position"] is None and calls["analysis"]["reference_range"] is None
        assert calls["export"]["figure_format"] is None and calls["export"]["quantities"] is None

    def test_a_quantity_implies_png_figures(self, calls, tmp_path, capsys):
        run(["map2d", str(tmp_path), "--roi", "390", "420", "--output-dir", str(tmp_path), "--quantity", "fwhm",
             "--quantity", "peak_area", *CALIBRATION, "--model", "Gaussian", "--peak", "404.5", "--json"], capsys)

        assert calls["export"]["figure_format"] == "png" and calls["export"]["quantities"] == ["fwhm", "peak_area"]
        assert calls["analysis"]["reference_range"] == (505.0, 535.0) and calls["analysis"]["known_reference_position"] == 520.7
        assert calls["analysis"]["model_name"] == "Gaussian" and calls["analysis"]["peak_positions"] == [404.5]


class TestReport:
    def test_a_report_without_calibration_or_statistics(self):
        statistic = {"mean": 404.5, "std": 0.2, "min": 404.0, "max": 405.0}
        summary = {
            "dataset": {"size_x": 4, "size_y": 3, "points": 100, "x_axis_unit": "1/cm"},
            "calibration": None,
            "fit": {
                "model": "Lorentzian", "settings": {"roi_minimum": 390.0, "roi_maximum": 420.0},
                "peaks": [
                    {"label": "Peak 1", "valid_pixels": 9, "status_counts": {"no_peak": 3, "valid": 9},
                     "statistics": {"peak_position": statistic, "fwhm": statistic, "r_squared": statistic},
                     "detection": {"q_limit": 0.01, "pixels_at_or_below_q_limit": 9},
                     "fit_window": {"minimum": statistic, "maximum": statistic}},
                    {"label": "Peak 2", "valid_pixels": 0, "status_counts": {"no_peak": 12},
                     "statistics": {"peak_position": None, "fwhm": None, "r_squared": None}, "detection": None,
                     "fit_window": {"minimum": None, "maximum": None}},
                ],
            },
        }

        report = cli.format_map_report(summary, {"summary": "out/summary.json"})

        assert "Calibration: none (raw axis)" in report and "region 390 to 420" in report
        assert "Peak 1: 9 valid pixels (no_peak 3, valid 9)" in report
        assert "peak_position: 404.5 +/- 0.2 (min 404, max 405)" in report
        assert "pixels at or below q = 0.01: 9" in report
        assert "fit window: 404.5 to 404.5" in report
        assert "Peak 2: 0 valid pixels" in report and "  fwhm: -" in report
        assert report.endswith("Wrote summary: out/summary.json")

    def test_a_report_with_calibration(self):
        offset = {"mean": -0.1, "std": 0.6, "min": -1.2, "max": 1.0}
        summary = {
            "dataset": {"size_x": 2, "size_y": 2, "points": 50, "x_axis_unit": "1/cm"},
            "calibration": {"valid": 3, "pixels": 4, "offset": offset},
            "fit": {"model": "Gaussian", "settings": {"roi_minimum": 1.0, "roi_maximum": 2.0}, "peaks": []},
        }

        assert "Calibration: 3 of 4 pixels valid, offset -0.1 +/- 0.6 (min -1.2, max 1)" in cli.format_map_report(summary, {})


class TestReportHint:
    def test_many_rejections_for_low_r_squared_get_a_note(self):
        summary = {
            "dataset": {"size_x": 4, "size_y": 3, "points": 100, "x_axis_unit": "1/cm"},
            "calibration": None,
            "fit": {
                "model": "Lorentzian", "settings": {"roi_minimum": 1.0, "roi_maximum": 2.0},
                "peaks": [{
                    "label": "Peak 1", "valid_pixels": 1, "status_counts": {"low_r_squared": 67, "valid": 1},
                    "statistics": {"peak_position": None, "fwhm": None, "r_squared": None},
                    "detection": None, "fit_window": {"minimum": None, "maximum": None},
                }],
            },
        }

        report = cli.format_map_report(summary, {})

        assert "67 pixels were rejected for low R squared" in report and "minimum_r_squared=0.4" in report
