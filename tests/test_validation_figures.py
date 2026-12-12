# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Figures of the validation experiments."""

import pytest

from spectramap import validation, validation_figures


@pytest.fixture(scope="module")
def results():
    return validation.run_experiments(quick=True, seed=1)


def test_a_figure_is_written_for_every_experiment_with_a_plot(results, tmp_path):
    paths = validation_figures.write_figures(results, tmp_path / "figures")

    assert set(paths) == set(validation_figures.PLOTS)
    assert paths["overlap_bias"].name == "overlap_bias.png"
    assert all(path.stat().st_size > 2000 for path in paths.values())


def test_other_formats_are_possible_and_missing_or_empty_experiments_are_skipped(results, tmp_path):
    paths = validation_figures.write_figures(
        {"overlap_bias": results["overlap_bias"], "pl_resolution": [], "independent_comparison": results["independent_comparison"]},
        tmp_path, "svg", 100,
    )

    assert set(paths) == {"overlap_bias"} and paths["overlap_bias"].suffix == ".svg"
