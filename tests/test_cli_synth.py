# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The spectramap-cli synth command."""

import pytest

from spectramap import cli


def test_the_command_writes_the_example_tree(tmp_path, capsys):
    code = cli.main(["synth", str(tmp_path / "examples")])
    out = capsys.readouterr().out

    assert code == 0 and "synthetic files" in out and "placeholder files" in out
    assert (tmp_path / "examples" / "synthetic" / "raman_1d" / "mos2_on_sio2.csv").exists()
    assert (tmp_path / "examples" / "experimental" / "pl_1d" / "hbn" / "README.md").exists()


def test_the_seed_option_changes_the_data(tmp_path):
    cli.main(["synth", str(tmp_path / "a"), "--seed", "1"])
    cli.main(["synth", str(tmp_path / "b"), "--seed", "2"])
    name = "synthetic/raman_1d/mos2_on_sio2.csv"

    assert (tmp_path / "a" / name).read_text() != (tmp_path / "b" / name).read_text()


def test_a_seed_must_be_a_whole_number(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["synth", str(tmp_path), "--seed", "many"])
