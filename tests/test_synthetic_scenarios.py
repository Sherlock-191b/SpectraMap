# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The scenarios of the measured archive: PDMS, WSe2, hBN/hBN and a fluorescence background."""

import re

import numpy as np
import pytest

from spectramap import cli
from spectramap.synthetic_1d import PL_SAMPLES, RAMAN_SAMPLES, make_pl_spectrum, make_raman_spectrum, write_spectrum_files


def names(sample):
    return [component.name for component in RAMAN_SAMPLES[sample][1]]


def height(sample, name):
    return next(component.height for component in RAMAN_SAMPLES[sample][1] if component.name == name)


def fitted_centers(tmp_path, capsys, spectrum, roi, peaks, *extra):
    path = write_spectrum_files(spectrum, tmp_path / "data")["data"]

    code = cli.main([
        "fit1d", str(path), "--roi", str(roi[0]), str(roi[1]), "--peaks", str(peaks),
        "--output-dir", str(tmp_path / "out"), *extra,
    ])
    out = capsys.readouterr().out

    assert code == 0, out

    return sorted(float(center) for center in re.findall(r"center (\S+) \+/-", out))


def test_pdms_has_its_own_bands_and_no_silicon_line():
    assert "Si" not in names("mos2_on_pdms") and "Si" not in names("pdms_substrate")
    assert {"PDMS Si-O-Si", "PDMS Si-C", "MoS2 E2g", "MoS2 A1g"} <= set(names("mos2_on_pdms"))
    assert "MoS2 E2g" not in names("pdms_substrate")


def test_the_pdms_band_is_where_the_literature_puts_it():
    spectrum = make_raman_spectrum("pdms_substrate", noise=0.0, fluorescence=0.0)
    window = (spectrum.x > 690) & (spectrum.x < 730)

    assert abs(spectrum.x[window][np.argmax(spectrum.y[window])] - 709.0) <= 1.0


def test_the_double_hbn_layer_is_stronger_than_a_single_one():
    assert height("hbn_hbn_on_sio2", "hBN E2g") > height("hbn_on_sio2", "hBN E2g")


def test_fluorescence_defaults_to_the_samples_level_and_can_be_overridden():
    default = make_raman_spectrum("mos2_on_pdms", seed=1)
    none = make_raman_spectrum("mos2_on_pdms", seed=1, fluorescence=0.0)
    middle = default.x.size // 2

    assert default.parameters["fluorescence"] == 150.0 and none.parameters["fluorescence"] == 0.0
    assert default.y[middle] - none.y[middle] == pytest.approx(150.0)
    assert make_raman_spectrum("mos2_on_sio2").parameters["fluorescence"] == 0.0


def test_a_negative_fluorescence_is_rejected():
    with pytest.raises(ValueError, match="fluorescence"):
        make_raman_spectrum("mos2_on_pdms", fluorescence=-1.0)


def test_wse2_has_one_broad_band_near_1_65_ev():
    spectrum = make_pl_spectrum("wse2_on_sio2", noise=0.0)

    assert 1.64 < spectrum.x[np.argmax(spectrum.y)] < 1.66
    assert [c.name for c in PL_SAMPLES["wse2_on_sio2"][1]] == ["A exciton", "A trion"]


@pytest.mark.parametrize("sample, roi, peaks, expected", [
    ("hbn_hbn_on_sio2", (1300.0, 1430.0), 1, [1366.0]),
    ("mos2_on_pdms", (365.0, 425.0), 2, [384.5, 404.5]),
    ("mos2_on_pdms", (465.0, 515.0), 1, [488.0]),
    ("mos2_on_pdms", (695.0, 725.0), 1, [709.0]),
    ("pdms_substrate", (695.0, 725.0), 1, [709.0]),
])
def test_the_new_raman_scenarios_are_recovered(tmp_path, capsys, sample, roi, peaks, expected):
    centers = fitted_centers(tmp_path, capsys, make_raman_spectrum(sample, seed=11), roi, peaks)

    assert centers == pytest.approx(expected, abs=1.0)


def test_a_strong_fluorescence_slope_is_handled_by_a_linear_baseline_in_the_region(tmp_path, capsys):
    spectrum = make_raman_spectrum("mos2_on_pdms", seed=12, fluorescence=600.0)

    centers = fitted_centers(
        tmp_path, capsys, spectrum, (365.0, 425.0), 2, "--baseline", "Linear", "--baseline-scope", "roi"
    )

    assert centers == pytest.approx([384.5, 404.5], abs=0.7)


def test_the_wse2_band_is_recovered(tmp_path, capsys):
    centers = fitted_centers(tmp_path, capsys, make_pl_spectrum("wse2_on_sio2", seed=13), (1.55, 1.75), 1)

    assert centers == pytest.approx([1.648], abs=0.015)
