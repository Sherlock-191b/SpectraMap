# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Entry point of the packaged SpectraMap application (used by PyInstaller)."""

import multiprocessing

from spectramap.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())