# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Allow the application to start with: python -m spectramap"""

from spectramap.app import main

if __name__ == "__main__":
    raise SystemExit(main())
