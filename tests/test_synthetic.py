# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Synthetic maps with known truth."""

import numpy as np
import pytest

from spectramap.data.data_loader import load_complete_dataset
from spectramap.data.file_detector import detect_files
from spectramap.data.header_parser import parse_header
from spectramap.synthetic import SILICON_POSITION, lorentzian, make_tmd_map, write_map_files


def test_the_same_seed_gives_the_same_map_and_another_seed_a_different_one():
    first = make_tmd_map(6, 5, seed=1)
    again = make_tmd_map(6, 5, seed=1)
    other = make_tmd_map(6, 5, seed=2)

    assert np.array_equal(first.dataset.spectra, again.dataset.spectra)
    assert not np.array_equal(first.dataset.spectra, other.dataset.spectra)


def test_the_map_and_its_truth_have_the_requested_shape():
    synthetic = make_tmd_map(7, 5, points=300)

    assert synthetic.dataset.spectra.shape == (5, 7, 300) and synthetic.dataset.spectral_axis.size == 300
    assert synthetic.dataset.metadata.size_x == 7 and synthetic.dataset.metadata.size_graph == 300
    for key in ("flake", "e2g_position", "a1g_position", "separation", "e2g_height", "a1g_height", "fwhm", "drift", "silicon_apparent_position"):
        assert synthetic.truth[key].shape == (5, 7)
    assert synthetic.parameters["seed"] == 0 and synthetic.parameters["size_x"] == 7


def test_part_of_the_map_is_flake():
    fraction = float(make_tmd_map(10, 8).truth["flake"].mean())

    assert 0.3 < fraction < 0.8


def test_the_silicon_line_appears_shifted_by_the_drift():
    synthetic = make_tmd_map(8, 6, seed=3, drift_amplitude=3.0)
    row, column = np.argwhere(~synthetic.truth["flake"])[0]
    spectrum = synthetic.dataset.spectra[row, column]
    axis = synthetic.dataset.spectral_axis

    assert abs(axis[np.argmax(spectrum)] - synthetic.truth["silicon_apparent_position"][row, column]) < 1.0
    assert synthetic.truth["silicon_apparent_position"][row, column] == pytest.approx(SILICON_POSITION + synthetic.truth["drift"][row, column])


def test_without_drift_the_silicon_line_is_at_its_position():
    synthetic = make_tmd_map(6, 5, drift_amplitude=0.0)

    assert np.all(synthetic.truth["drift"] == 0.0)
    assert np.allclose(synthetic.truth["silicon_apparent_position"], SILICON_POSITION)


def test_the_flake_pixels_carry_the_two_peaks():
    synthetic = make_tmd_map(8, 6, seed=3, drift_amplitude=0.0, noise=0.0)
    row, column = np.argwhere(synthetic.truth["flake"])[0]
    axis = synthetic.dataset.spectral_axis
    spectrum = synthetic.dataset.spectra[row, column]
    window = (axis > 390) & (axis < 420)

    assert abs(axis[window][np.argmax(spectrum[window])] - synthetic.truth["a1g_position"][row, column]) < 0.6
    assert synthetic.truth["e2g_height"][row, column] > 0.0 and np.all(synthetic.truth["e2g_height"][~synthetic.truth["flake"]] == 0.0)


def test_the_lorentzian_peaks_at_its_height_and_halves_at_half_width():
    assert lorentzian(10.0, 10.0, 4.0, 7.0) == pytest.approx(7.0)
    assert lorentzian(12.0, 10.0, 4.0, 7.0) == pytest.approx(3.5)


@pytest.mark.parametrize("options", [{"size_x": 1}, {"size_y": 1}, {"points": 10}, {"axis_range": (5.0, 1.0)}, {"fwhm": 0.0}, {"silicon_fwhm": -1.0}, {"noise": -1.0}])
def test_invalid_parameters_are_rejected(options):
    with pytest.raises(ValueError):
        make_tmd_map(**options)


def test_the_files_round_trip_through_the_loaders(tmp_path):
    synthetic = make_tmd_map(6, 5, seed=4)

    paths = write_map_files(synthetic, tmp_path / "files", stem="demo")
    loaded = load_complete_dataset(paths["header"], paths["x"], paths["y"])

    assert set(paths) == {"header", "x", "y"} and paths["header"].name == "demo_header.txt"
    assert parse_header(paths["header"]) == synthetic.dataset.metadata
    assert np.allclose(loaded.spectra, synthetic.dataset.spectra, rtol=1e-6, atol=1e-6)
    assert np.allclose(loaded.spectral_axis, synthetic.dataset.spectral_axis)


def test_the_folder_is_recognised_by_content(tmp_path):
    write_map_files(make_tmd_map(6, 5), tmp_path, stem="scan")

    detection = detect_files(tmp_path)

    assert detection.is_complete and detection.header_path.name == "scan_header.txt"
