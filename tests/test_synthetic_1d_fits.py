# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The synthetic spectra are analysed through the real fit1d command."""

import re

import pytest

from spectramap import cli
from spectramap.synthetic_1d import make_pl_spectrum, make_raman_spectrum, write_spectrum_files


def fitted_centers(tmp_path, capsys, spectrum, roi, peaks):
    path = write_spectrum_files(spectrum, tmp_path / "data")["data"]

    code = cli.main([
        "fit1d", str(path), "--roi", str(roi[0]), str(roi[1]), "--peaks", str(peaks),
        "--output-dir", str(tmp_path / "out"),
    ])
    out = capsys.readouterr().out

    assert code == 0, out

    return sorted(float(center) for center in re.findall(r"center (\S+) \+/-", out))


@pytest.mark.parametrize("sample, roi, peaks, expected", [
    ("si_sio2_substrate", (500.0, 540.0), 1, [520.7]),
    ("hbn_on_sio2", (1300.0, 1430.0), 1, [1366.0]),
    ("mos2_on_sio2", (365.0, 425.0), 2, [384.5, 404.5]),
    ("hbn_on_mos2_on_sio2", (365.0, 425.0), 2, [384.5, 404.5]),
    ("hbn_on_mos2_on_sio2", (1300.0, 1430.0), 1, [1366.0]),
    ("hbn_mos2_hbn_on_sio2", (365.0, 425.0), 2, [384.5, 404.5]),
    ("hbn_mos2_hbn_on_sio2", (1300.0, 1430.0), 1, [1366.0]),
])
def test_the_raman_lines_are_recovered(tmp_path, capsys, sample, roi, peaks, expected):
    centers = fitted_centers(tmp_path, capsys, make_raman_spectrum(sample, seed=7), roi, peaks)

    assert centers == pytest.approx(expected, abs=0.5)


@pytest.mark.parametrize("sample, expected, tolerance", [
    ("mos2_on_sio2", 1.853, 0.02),
    ("hbn_on_mos2_on_sio2", 1.861, 0.02),
    ("hbn_mos2_hbn_on_sio2", 1.8685, 0.015),
])
def test_the_main_pl_band_is_recovered(tmp_path, capsys, sample, expected, tolerance):
    centers = fitted_centers(tmp_path, capsys, make_pl_spectrum(sample, seed=8), (1.74, 1.96), 1)

    assert centers == pytest.approx([expected], abs=tolerance)
