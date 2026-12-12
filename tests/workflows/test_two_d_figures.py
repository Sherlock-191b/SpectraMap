# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Heat-map figures written by the 2D export."""

import copy

import pytest

from spectramap.core.errors import ExportError
from spectramap.synthetic import make_tmd_map
from spectramap.workflows import two_d


@pytest.fixture(scope="module")
def application():
    synthetic = make_tmd_map(8, 6, seed=2, drift_amplitude=1.0)

    return two_d.fit_map(synthetic.dataset, (390.0, 420.0), peak_positions=[404.5])


def test_no_figures_are_written_without_a_format(application, tmp_path):
    assert set(two_d.export_map_results(application, tmp_path)) == {"fit_map", "summary"}


def test_figures_are_written_for_the_chosen_quantities(application, tmp_path):
    paths = two_d.export_map_results(
        application, tmp_path, figure_format="png", quantities=["peak_position", "r_squared"]
    )

    assert set(paths) == {"fit_map", "summary", "figure_peak_position", "figure_r_squared"}
    assert paths["figure_peak_position"].name == "map_peak_position.png"
    assert paths["figure_peak_position"].stat().st_size > 1000


def test_the_default_quantities_are_used_with_a_format(application, tmp_path):
    paths = two_d.export_map_results(application, tmp_path, figure_format="svg")

    assert set(paths) == {"fit_map", "summary", *[f"figure_{name}" for name in two_d.DEFAULT_FIGURE_QUANTITIES]}
    assert all(path.suffix == ".svg" and path.exists() for key, path in paths.items() if key.startswith("figure_"))


def test_several_peaks_get_numbered_figures(application, tmp_path):
    clone = copy.copy(application)
    clone.peak_result_maps = [application.fit_result_map, application.fit_result_map]
    clone.peak_labels = ["Peak 1", "Peak 2"]

    paths = two_d.export_map_results(clone, tmp_path, figure_format="png", quantities=["fwhm"])

    assert set(paths) == {"fit_map", "multi_peak", "summary", "figure_peak1_fwhm", "figure_peak2_fwhm"}
    assert paths["figure_peak2_fwhm"].name == "map_peak2_fwhm.png"


def test_an_unknown_quantity_is_rejected_before_anything_is_written(application, tmp_path):
    with pytest.raises(ValueError, match="Unknown quantity: bogus"):
        two_d.export_map_results(application, tmp_path, figure_format="png", quantities=["bogus"])

    assert not list(tmp_path.iterdir())


def test_an_unsupported_format_is_an_export_error(application, tmp_path):
    with pytest.raises(ExportError):
        two_d.export_map_results(application, tmp_path, figure_format="xyz", quantities=["fwhm"])
