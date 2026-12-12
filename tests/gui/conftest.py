# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import pytest


@pytest.fixture(autouse=True)
def _qt_application(qapp):
    return qapp
