# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Complete analyses that run without the graphical interface."""

from .one_d import (
    analyze_file,
    apply_baseline,
    export_results,
    fit_peaks,
    load_dataset,
    new_state,
)
from .two_d import (
    analyze_map,
    calibrate_map,
    export_map_results,
    find_target_peak,
    fit_map,
    load_map,
    load_map_folder,
)

__all__ = [
    "analyze_file",
    "analyze_map",
    "apply_baseline",
    "calibrate_map",
    "export_map_results",
    "export_results",
    "find_target_peak",
    "fit_map",
    "fit_peaks",
    "load_dataset",
    "load_map",
    "load_map_folder",
    "new_state",
]
