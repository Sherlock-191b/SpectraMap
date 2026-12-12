# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The validation documentation stays in step with the code."""

from pathlib import Path

from spectramap import validation, validation_report

README = Path(__file__).resolve().parents[1] / "docs" / "validation" / "README.md"


def test_every_described_experiment_is_in_the_readme():
    text = README.read_text(encoding="utf-8")

    assert [name for name in validation_report.DESCRIPTIONS if f"`{name}`" not in text] == []


def test_every_experiment_that_runs_has_a_description():
    results = validation.run_experiments(quick=True)

    assert set(results) <= set(validation_report.DESCRIPTIONS)
