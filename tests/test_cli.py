# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The spectramap-cli command line."""

import argparse
import json
import runpy
import sys

import numpy as np
import pytest

from spectramap import __version__, cli
from spectramap.workflows import one_d as workflow


@pytest.fixture
def spectrum(tmp_path, make_spectrum):
    def write(baseline=0.0):
        x, y = make_spectrum(
            [("lorentzian", 50.0, 6.0, 100.0)], x_min=0.0, x_max=100.0, points=1001,
            baseline=baseline, noise=0.3, seed=1,
        )
        path = tmp_path / "scan.csv"
        np.savetxt(path, np.column_stack([x, y]), delimiter=",", header="shift,intensity", comments="")

        return path

    return write


def run(argv, capsys):
    code = cli.main(argv)
    captured = capsys.readouterr()

    return code, captured.out, captured.err


class TestArgumentTypes:
    def test_a_column_is_a_position_or_a_name(self):
        assert cli._column("3") == 3 and cli._column("shift") == "shift"

    @pytest.mark.parametrize("text, expected", [("auto", "auto"), (" AUTO ", "auto"), ("3", 3), ("8", 8)])
    def test_peak_counts(self, text, expected):
        assert cli._peak_count(text) == expected

    @pytest.mark.parametrize("text", ["many", "0", "9"])
    def test_bad_peak_counts_are_rejected(self, text):
        with pytest.raises(argparse.ArgumentTypeError):
            cli._peak_count(text)

    @pytest.mark.parametrize("text, expected", [
        ("degree=3", ("degree", 3)), ("lambda=1e5", ("lambda", 100000.0)), ("iterative=True", ("iterative", True)),
        ("direction=Positive only", ("direction", "Positive only")), (" a = b ", ("a", "b")),
    ])
    def test_key_value_pairs_are_converted(self, text, expected):
        assert cli._key_value(text) == expected

    @pytest.mark.parametrize("text", ["novalue", "=3"])
    def test_malformed_key_value_pairs_are_rejected(self, text):
        with pytest.raises(argparse.ArgumentTypeError):
            cli._key_value(text)

    def test_numbers_are_formatted_compactly(self):
        assert cli._number(None) == "-" and cli._number(1.23456789) == "1.23457"


class TestFit1d:
    def test_a_fit_prints_a_report_and_writes_the_files(self, spectrum, tmp_path, capsys):
        out_dir = tmp_path / "out"

        code, out, err = run(["fit1d", str(spectrum()), "--roi", "40", "60", "--output-dir", str(out_dir),
                              "--figure-format", "png", "--dpi", "72"], capsys)

        assert code == 0 and err == ""
        assert "Model: Lorentzian, 1 peak(s)" in out and "  Peak 1: center" in out and "Wrote figure" in out
        assert "Region: 40 to 60" in out
        for name in ("scan_curves.csv", "scan_peaks.csv", "scan_summary.json", "scan_fit.png"):
            assert (out_dir / name).is_file()

    def test_json_output_is_the_summary(self, spectrum, tmp_path, capsys):
        code, out, _ = run(["fit1d", str(spectrum()), "--roi", "40", "60", "--output-dir", str(tmp_path / "o"), "--json"], capsys)

        assert code == 0 and json.loads(out)["fit"]["peak_count"] == 1

    def test_a_baseline_is_applied_with_its_options(self, spectrum, tmp_path, capsys):
        code, out, _ = run(["fit1d", str(spectrum(5.0)), "--roi", "30", "70", "--baseline", "Linear",
                            "--baseline-param", "edge_points=5", "--output-dir", str(tmp_path / "o")], capsys)

        assert code == 0 and "Baseline: Linear (Full Dataset)" in out

    def test_the_baseline_can_be_limited_to_the_roi(self, spectrum, tmp_path, capsys):
        code, out, _ = run(["fit1d", str(spectrum(5.0)), "--roi", "30", "70", "--baseline", "Linear", "--baseline-scope", "roi",
                            "--fit-data", "raw", "--stem", "named", "--output-dir", str(tmp_path / "o")], capsys)

        assert code == 0 and "Baseline: Linear (Selected ROI)" in out and (tmp_path / "o" / "named_summary.json").is_file()

    def test_no_fit_stops_after_the_baseline(self, spectrum, tmp_path, capsys):
        code, out, _ = run(["fit1d", str(spectrum(5.0)), "--baseline", "Linear", "--no-fit", "--figure-format", "svg",
                            "--output-dir", str(tmp_path / "o")], capsys)

        assert code == 0 and "Model:" not in out and "Wrote curves" in out and "Wrote figure" in out
        assert json.loads((tmp_path / "o" / "scan_summary.json").read_text(encoding="utf-8"))["fit"] is None

    @pytest.mark.parametrize("extra, message", [
        (["--roi", "50", "50.5"], "at least eight"),
        (["--baseline", "Linear", "--baseline-scope", "roi"], "Select an ROI"),
        (["--fit-data", "corrected"], "No applied baseline"),
    ])
    def test_analysis_problems_are_reported_with_exit_code_one(self, spectrum, tmp_path, capsys, extra, message):
        code, out, err = run(["fit1d", str(spectrum()), "--output-dir", str(tmp_path / "o"), *extra], capsys)

        assert code == 1 and out == "" and err.startswith("spectramap-cli: error:") and message in err

    def test_a_missing_file_is_reported(self, tmp_path, capsys):
        code, _, err = run(["fit1d", str(tmp_path / "none.csv"), "--output-dir", str(tmp_path / "o")], capsys)

        assert code == 1 and "error:" in err


class TestReport:
    def test_a_selection_note_is_included(self, spectrum):
        state = workflow.analyze_file(spectrum(), roi=(40, 60))
        state.fit_result.fit_settings["selection_note"] = "Selection stopped."

        assert "Selection: Selection stopped." in cli.format_report(state, {})


class TestProgram:
    def test_the_version_is_printed(self, capsys):
        with pytest.raises(SystemExit) as info:
            cli.main(["--version"])

        assert info.value.code == 0 and __version__ in capsys.readouterr().out

    def test_a_command_is_required(self, capsys):
        with pytest.raises(SystemExit) as info:
            cli.main([])

        assert info.value.code == 2

    def test_an_invalid_peak_count_is_a_usage_error(self, capsys):
        with pytest.raises(SystemExit) as info:
            cli.main(["fit1d", "x.csv", "--output-dir", "o", "--peaks", "0"])

        assert info.value.code == 2

    @pytest.mark.filterwarnings("ignore:.spectramap.cli. found in sys.modules:RuntimeWarning")
    def test_the_module_can_be_run_directly(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["spectramap-cli", "--version"])

        with pytest.raises(SystemExit) as info:
            runpy.run_module("spectramap.cli", run_name="__main__")

        assert info.value.code == 0 and __version__ in capsys.readouterr().out
