# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The Markdown validation report."""

from spectramap import __version__, validation_report


def test_the_report_has_a_section_a_table_and_a_figure_per_experiment(tmp_path):
    results = {
        "overlap_bias": [{"a": 1, "b": 2.5}, {"a": 2, "b": 3.0}],
        "custom_experiment": [{"x": 1}],
        "empty": [],
    }
    (tmp_path / "overlap_bias.png").write_bytes(b"x")

    path = validation_report.write_report(results, tmp_path / "out_missing", quick=True, seed=4)
    assert path.name == "validation_report.md" and path.parent.is_dir()

    (tmp_path / "out_missing" / "overlap_bias.png").write_bytes(b"x")
    text = validation_report.write_report(results, tmp_path / "out_missing", quick=True, seed=4).read_text(encoding="utf-8")

    assert "## Bias from a neighbouring line" in text and "![Bias from a neighbouring line](overlap_bias.png)" in text
    assert "| a | b |" in text and "| 1 | 2.5 |" in text and "| 2 | 3 |" in text
    assert "## Custom experiment" in text and "No description is available for this experiment." in text
    assert "![Custom experiment]" not in text and "No rows were produced." in text


def test_the_report_names_the_run_and_the_environment(tmp_path):
    text = validation_report.write_report({"runtime_scaling": [{"pixels": 4}]}, tmp_path, quick=True, seed=4).read_text(encoding="utf-8")

    assert f"SpectraMap {__version__}; seed 4; quick grid." in text
    assert "- numpy:" in text and "--seed 4 --quick`." in text


def test_a_full_run_is_described_as_such_and_the_limitations_are_listed(tmp_path):
    text = validation_report.format_report({}, {"python": "3"}, False, 0)

    assert "full grid" in text and "--quick" not in text and "## Known limitations" in text
