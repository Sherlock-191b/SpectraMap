# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Every module in the package must import without a display."""

import importlib
import pkgutil

import pytest

import spectramap


def _module_names():
    return sorted(
        info.name
        for info in pkgutil.walk_packages(
            spectramap.__path__, prefix="spectramap."
        )
    )


@pytest.mark.parametrize("module_name", _module_names())
def test_module_imports(module_name):
    importlib.import_module(module_name)