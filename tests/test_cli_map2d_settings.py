# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Fit settings given to spectramap-cli map2d."""

import json

import pytest

from spectramap import cli


@pytest.fixture
def calls(monkeypatch):
    seen = {}

    def analyze(dataset, roi, **kwargs):
        seen.update(kwargs)

        return "application", None

    monkeypatch.setattr(cli, "load_map_folder", lambda folder, ordering: "dataset")
    monkeypatch.setattr(cli, "analyze_map", analyze)
    monkeypatch.setattr(cli, "export_map_results", lambda *args, **kwargs: {})
    monkeypatch.setattr(cli, "build_map_summary", lambda application, calibration: {"ok": True})

    return seen


def argv(tmp_path, *extra):
    return ["map2d", str(tmp_path), "--roi", "390", "420", "--output-dir", str(tmp_path), "--json", *extra]


def test_without_fit_settings_none_are_passed(calls, tmp_path, capsys):
    assert cli.main(argv(tmp_path)) == 0
    assert calls["settings"] is None
    assert json.loads(capsys.readouterr().out) == {"ok": True}


def test_fit_settings_are_converted_and_passed_on(calls, tmp_path):
    code = cli.main(argv(
        tmp_path, "--fit-setting", "local_window_multiplier=1.5", "--fit-setting", "detect_before_fit=false",
        "--fit-setting", "minimum_r_squared=0.9", "--fit-setting", "maximum_fev=2000",
    ))

    assert code == 0
    assert calls["settings"] == {
        "local_window_multiplier": 1.5, "detect_before_fit": False, "minimum_r_squared": 0.9, "maximum_fev": 2000,
    }


def test_a_malformed_fit_setting_is_rejected(calls, tmp_path):
    with pytest.raises(SystemExit):
        cli.main(argv(tmp_path, "--fit-setting", "novalue"))
