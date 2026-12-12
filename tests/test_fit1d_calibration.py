# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Warnings and axis calibration of a single 1D spectrum."""

import numpy as np
import pytest

from spectramap import cli
from spectramap.core.errors import FitError
from spectramap.workflows import one_d


def _write(path, offset=-2.8):
    x = np.linspace(300.0, 600.0, 601)

    def line(center, height, fwhm):
        return height / (1.0 + ((x - center) / (fwhm / 2.0)) ** 2)

    y = 50.0 + line(520.7 + offset, 5000.0, 5.0) + line(380.0, 1500.0, 6.0)
    y = y + np.random.default_rng(3).normal(0.0, 5.0, x.size)
    np.savetxt(path, np.column_stack([x, y]), fmt="%.6f", delimiter="\t")

    return path


def _run(capsys, *arguments):
    code = cli.main(["fit1d", *[str(argument) for argument in arguments]])
    captured = capsys.readouterr()

    return code, captured.out, captured.err


class TestCalibration:
    def test_the_axis_is_shifted_so_the_reference_line_sits_at_its_known_position(self, tmp_path):
        state = one_d.analyze_file(
            _write(tmp_path / "s.txt"), roi=(360.0, 430.0), fit_baseline="Linear",
            reference_position=520.7, reference_range=(500.0, 540.0),
        )
        calibration = state.fit_result.fit_settings["axis_calibration"]

        assert calibration["shift"] == pytest.approx(2.8, abs=0.1)
        assert calibration["fitted_position"] == pytest.approx(517.9, abs=0.1)
        assert state.dataset.metadata["axis_calibration"] == calibration
        assert state.fit_result.peak_results[0].center == pytest.approx(382.8, abs=0.2)
        assert state.dataset.x_values[0] == pytest.approx(300.0 + calibration["shift"])

    def test_a_reference_position_and_range_go_together(self, tmp_path):
        path = _write(tmp_path / "s.txt")

        with pytest.raises(ValueError, match="given together"):
            one_d.analyze_file(path, reference_position=520.7)

        with pytest.raises(ValueError, match="given together"):
            one_d.analyze_file(path, reference_range=(500.0, 540.0))

    def test_an_unreliable_reference_line_stops_the_analysis(self, tmp_path, monkeypatch):
        monkeypatch.setattr(one_d, "review_fit", lambda fit: ["R squared 0.100 is below 0.85."])

        with pytest.raises(FitError, match="could not be fitted reliably.*R squared 0.100"):
            one_d.analyze_file(
                _write(tmp_path / "s.txt"), reference_position=520.7, reference_range=(500.0, 540.0)
            )


class TestWarnings:
    def test_review_warnings_join_the_fit_warnings_once(self, tmp_path, monkeypatch):
        monkeypatch.setattr(one_d, "review_fit", lambda fit: ["Peak 1: test warning.", "Peak 1: test warning."])

        state = one_d.analyze_file(_write(tmp_path / "s.txt"), roi=(360.0, 430.0))

        assert state.fit_result.warnings.count("Peak 1: test warning.") == 1

    def test_a_clean_fit_adds_none(self, tmp_path):
        state = one_d.analyze_file(_write(tmp_path / "s.txt"), roi=(360.0, 430.0), fit_baseline="Linear")

        assert not any(
            "R squared" in message or "uncertainty" in message or "noise level" in message
            for message in state.fit_result.warnings
        )


class TestCommand:
    def test_the_report_names_the_calibration_and_the_summary_records_it(self, tmp_path, capsys):
        code, out, _ = _run(
            capsys, _write(tmp_path / "s.txt"), "--roi", 360, 430, "--fit-baseline", "Linear",
            "--reference-position", 520.7, "--reference-range", 500, 540, "--output-dir", tmp_path / "out",
        )

        assert code == 0 and "Axis calibration: shifted by +2." in out and "was fitted at 517.9" in out

        summary = next((tmp_path / "out").glob("*_summary.json")).read_text(encoding="utf-8")

        assert "axis_calibration" in summary

    def test_the_calibration_is_reported_without_a_fit(self, tmp_path, capsys):
        code, out, _ = _run(
            capsys, _write(tmp_path / "s.txt"), "--no-fit",
            "--reference-position", 520.7, "--reference-range", 500, 540, "--output-dir", tmp_path / "out",
        )

        assert code == 0 and "Axis calibration:" in out and "Model:" not in out

    def test_warnings_are_printed_in_the_report(self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr(one_d, "review_fit", lambda fit: ["Peak 1: test warning."])

        code, out, _ = _run(capsys, _write(tmp_path / "s.txt"), "--roi", 360, 430, "--output-dir", tmp_path / "out")

        assert code == 0 and "Warning: Peak 1: test warning." in out

    def test_the_two_reference_options_go_together(self, tmp_path, capsys):
        code, _, err = _run(
            capsys, _write(tmp_path / "s.txt"), "--reference-position", 520.7, "--output-dir", tmp_path / "out"
        )

        assert code != 0 and "must be given together" in err


def test_the_error_message_has_one_full_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(one_d, "review_fit", lambda fit: ["R squared 0.100 is below 0.85."])

    with pytest.raises(FitError) as caught:
        one_d.analyze_file(_write(tmp_path / "s.txt"), reference_position=520.7, reference_range=(500.0, 540.0))

    assert str(caught.value).endswith("below 0.85.") and not str(caught.value).endswith("..")
