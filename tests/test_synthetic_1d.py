# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Synthetic 1D Raman and photoluminescence spectra."""

import json

import numpy as np
import pytest

from spectramap.data.one_d_loader import create_one_d_dataset
from spectramap.synthetic_1d import (
    EV_NANOMETRE,
    PL_SAMPLES,
    RAMAN_SAMPLES,
    SAMPLE_TITLES,
    make_pl_spectrum,
    make_raman_spectrum,
    pseudo_voigt,
    write_spectrum_files,
)


def test_the_line_shapes_have_their_height_and_half_height():
    assert pseudo_voigt(10.0, 10.0, 4.0, 7.0, 1.0) == pytest.approx(7.0)
    assert pseudo_voigt(10.0, 10.0, 4.0, 7.0, 0.0) == pytest.approx(7.0)

    for shape in (1.0, 0.0, 0.3):
        assert pseudo_voigt(12.0, 10.0, 4.0, 7.0, shape) == pytest.approx(3.5)


def test_every_sample_has_a_title():
    assert set(RAMAN_SAMPLES) | set(PL_SAMPLES) <= set(SAMPLE_TITLES)


SILICON_SAMPLES = [
    name for name, (_, components) in RAMAN_SAMPLES.items() if any(c.name == "Si" for c in components)
]


@pytest.mark.parametrize("sample", SILICON_SAMPLES)
def test_silicon_is_the_strongest_raman_line_of_every_sample_with_silicon(sample):
    spectrum = make_raman_spectrum(sample, noise=0.0)

    assert abs(spectrum.x[np.argmax(spectrum.y)] - 520.7) <= 1.0
    assert spectrum.technique == "raman" and spectrum.x_label == "Raman shift (cm-1)"


def test_the_stack_carries_all_the_lines_of_its_layers():
    names = [component.name for component in make_raman_spectrum("hbn_mos2_hbn_on_sio2").components]

    assert {"Si", "MoS2 E2g", "MoS2 A1g", "hBN E2g"} <= set(names)
    assert "hBN E2g" not in [c.name for c in make_raman_spectrum("mos2_on_sio2").components]


def test_the_hbn_line_is_at_its_position():
    spectrum = make_raman_spectrum("hbn_on_sio2", noise=0.0)
    window = (spectrum.x > 1300) & (spectrum.x < 1430)

    assert abs(spectrum.x[window][np.argmax(spectrum.y[window])] - 1366.0) <= 1.0


def test_the_same_seed_gives_the_same_spectrum_and_another_seed_another_noise():
    first = make_raman_spectrum("mos2_on_sio2", seed=1)

    assert np.array_equal(first.y, make_raman_spectrum("mos2_on_sio2", seed=1).y)
    assert not np.array_equal(first.y, make_raman_spectrum("mos2_on_sio2", seed=2).y)


def test_the_noise_level_is_the_requested_one():
    noisy = make_raman_spectrum("mos2_on_sio2", seed=3, noise=3.0)
    clean = make_raman_spectrum("mos2_on_sio2", noise=0.0)

    assert 2.7 < float(np.std(noisy.y - clean.y)) < 3.3


@pytest.mark.parametrize("options", [{"points": 10}, {"axis_range": (5.0, 1.0)}, {"noise": -1.0}])
def test_invalid_raman_options_are_rejected(options):
    with pytest.raises(ValueError):
        make_raman_spectrum("mos2_on_sio2", **options)


def test_an_unknown_sample_is_rejected_with_the_choices():
    with pytest.raises(ValueError, match="Unknown Raman sample: nothing"):
        make_raman_spectrum("nothing")

    with pytest.raises(ValueError, match="Unknown PL sample: nothing"):
        make_pl_spectrum("nothing")


def test_the_pl_bands_sit_where_expected():
    spectrum = make_pl_spectrum("mos2_on_sio2", noise=0.0)

    assert 1.84 < spectrum.x[np.argmax(spectrum.y)] < 1.87
    assert np.interp(2.0, spectrum.x, spectrum.y) > 1.5 * np.interp(2.15, spectrum.x, spectrum.y)
    assert spectrum.x_label == "Energy (eV)"


def test_the_encapsulated_stack_has_a_narrower_brighter_a_exciton():
    free = {c.name: c for c in PL_SAMPLES["mos2_on_sio2"][1]}
    stack = {c.name: c for c in PL_SAMPLES["hbn_mos2_hbn_on_sio2"][1]}

    assert stack["A exciton"].fwhm < free["A exciton"].fwhm and stack["A exciton"].height > free["A exciton"].height


def test_the_hbn_pl_control_has_no_features():
    spectrum = make_pl_spectrum("hbn_on_sio2", noise=0.0)
    expected = spectrum.parameters["baseline"] + spectrum.parameters["baseline_slope"] * (spectrum.x - spectrum.x[0])

    assert spectrum.components == () and np.allclose(spectrum.y, expected)


def test_a_wavelength_axis_is_the_same_spectrum_on_an_increasing_axis():
    in_ev = make_pl_spectrum("mos2_on_sio2", noise=0.0)
    in_nm = make_pl_spectrum("mos2_on_sio2", noise=0.0, axis_unit="nm")

    assert in_nm.x_label == "Wavelength (nm)" and np.all(np.diff(in_nm.x) > 0)
    assert np.allclose(in_nm.x, EV_NANOMETRE / in_ev.x[::-1]) and np.allclose(in_nm.y, in_ev.y[::-1])
    assert abs(in_nm.x[np.argmax(in_nm.y)] - EV_NANOMETRE / in_ev.x[np.argmax(in_ev.y)]) < 1.5


@pytest.mark.parametrize("options", [{"axis_unit": "THz"}, {"axis_range": (0.0, 2.0)}, {"points": 10}, {"noise": -1.0}])
def test_invalid_pl_options_are_rejected(options):
    with pytest.raises(ValueError):
        make_pl_spectrum("mos2_on_sio2", **options)


def test_the_files_round_trip_through_the_1d_loader(tmp_path):
    spectrum = make_raman_spectrum("hbn_mos2_hbn_on_sio2", seed=4)

    paths = write_spectrum_files(spectrum, tmp_path / "data")
    loaded = create_one_d_dataset(paths["data"], 0, 1)

    assert paths["data"].name == "hbn_mos2_hbn_on_sio2.csv" and paths["truth"].name == "hbn_mos2_hbn_on_sio2_truth.json"
    assert loaded.x_label == "Raman shift (cm-1)" and loaded.y_label == "Intensity (counts)"
    assert np.allclose(loaded.x_values, spectrum.x, rtol=1e-7) and np.allclose(loaded.y_values, spectrum.y, rtol=1e-7)


def test_the_truth_file_lists_the_components_and_says_the_data_is_synthetic(tmp_path):
    spectrum = make_pl_spectrum("hbn_on_mos2_on_sio2", seed=5)

    paths = write_spectrum_files(spectrum, tmp_path, stem="custom")
    truth = json.loads(paths["truth"].read_text(encoding="utf-8"))

    assert paths["data"].name == "custom.csv" and truth["synthetic"] is True and "illustrative" in truth["note"]
    assert [c["name"] for c in truth["components"]] == ["A exciton", "A trion", "B exciton"]
    assert truth["components"][0]["position"] == 1.868 and truth["parameters"]["component_unit"] == "eV"
