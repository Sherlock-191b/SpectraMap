# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Command line: spectramap-cli."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys

from . import __version__
from .core.constants import (
    BASELINE_FIT_MODES,
    DEFAULT_DPI,
    DEFAULT_PEAK_DIRECTION,
    FITTING_MODELS,
    MAXIMUM_MANUAL_PEAKS,
    PEAK_DIRECTIONS,
)
from .core.errors import SpectraMapError
from .export.one_d_fit_exporter import build_fit_summary, peak_table_rows
from .synthetic_set import DEFAULT_SEED, build_examples
from .validation import format_results, run_experiments, write_results
from .validation_figures import write_figures
from .validation_report import write_report
from .visualization.quantity_labels import QUANTITY_LABELS
from .workflows.one_d import (
    BASELINE_SCOPE_FULL,
    BASELINE_SCOPE_ROI,
    FIT_SOURCE_CORRECTED,
    FIT_SOURCE_RAW,
    analyze_file,
    export_results,
)
from .workflows.two_d import (
    analyze_map,
    build_map_summary,
    export_map_results,
    load_map,
    load_map_folder,
)

_SCOPES = {"full": BASELINE_SCOPE_FULL, "roi": BASELINE_SCOPE_ROI}
_SOURCES = {"auto": None, "raw": FIT_SOURCE_RAW, "corrected": FIT_SOURCE_CORRECTED}


def _column(text: str):
    """A column given as a number is a position; anything else is a name."""
    try:
        return int(text)
    except ValueError:
        return text


def _peak_count(text: str):
    if text.strip().lower() == "auto":
        return "auto"

    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a whole number or 'auto', not '{text}'"
        ) from None

    if not 1 <= value <= MAXIMUM_MANUAL_PEAKS:
        raise argparse.ArgumentTypeError(
            f"the peak count must be between 1 and {MAXIMUM_MANUAL_PEAKS}"
        )

    return value


def _convert(text: str):
    if text.lower() in ("true", "false"):
        return text.lower() == "true"

    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            continue

    return text


def _key_value(text: str):
    key, separator, value = text.partition("=")

    if not separator or not key.strip():
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, not '{text}'")

    return key.strip(), _convert(value.strip())


def _number(value) -> str:
    return "-" if value is None else f"{float(value):.6g}"


def format_report(state, paths) -> str:
    """Describe the analysis and the written files as plain text."""
    dataset = state.dataset
    bounds = state.roi.normalized_bounds()

    lines = [
        f"Dataset: {dataset.dataset_name} ({dataset.point_count} points)",
        "Region: "
        + ("all data" if bounds is None else f"{bounds[0]:.6g} to {bounds[1]:.6g}"),
    ]

    calibration = dataset.metadata.get("axis_calibration")

    if calibration is not None:
        lines.append(
            f"Axis calibration: shifted by {calibration['shift']:+.4g}; the reference line was "
            f"fitted at {calibration['fitted_position']:.6g} and set to {calibration['reference_position']:.6g}"
        )

    baseline = state.baseline_result

    if baseline is not None:
        scope = baseline.parameters.get("scope", "")
        lines.append(f"Baseline: {baseline.method} ({scope})")

    fit = state.fit_result

    if fit is not None:
        lines.append(
            f"Model: {fit.model_name}, {len(fit.peak_results)} peak(s), "
            f"R squared {_number(fit.r_squared)}"
        )

        note = fit.fit_settings.get("selection_note")

        if note:
            lines.append(f"Selection: {note}")

        for row in peak_table_rows(fit):
            lines.append(
                f"  Peak {row['peak']}: center {_number(row['center'])} "
                f"+/- {_number(row['center_error'])}, "
                f"FWHM {_number(row['fwhm'])} +/- {_number(row['fwhm_error'])}, "
                f"height {_number(row['height'])}, area {_number(row['area'])}"
            )

    if fit is not None:
        lines += [f"Warning: {message}" for message in fit.warnings]

    lines += [f"Wrote {kind}: {path}" for kind, path in paths.items()]

    return "\n".join(lines)


def run_fit1d(args) -> int:
    """Run the 1D analysis described by the parsed arguments."""
    if (args.reference_position is None) != (args.reference_range is None):
        raise ValueError(
            "--reference-position and --reference-range must be given together."
        )

    state = analyze_file(
        args.input,
        x_column=args.x_column,
        y_column=args.y_column,
        roi=None if args.roi is None else tuple(args.roi),
        baseline_method=args.baseline,
        baseline_parameters=dict(args.baseline_param),
        baseline_scope=_SCOPES[args.baseline_scope],
        model_name=args.model,
        fit_baseline=args.fit_baseline,
        peak_count=None if args.no_fit else args.peaks,
        peak_direction=args.direction,
        fit_data_source=_SOURCES[args.fit_data],
        reference_position=args.reference_position,
        reference_range=None if args.reference_range is None else tuple(args.reference_range),
    )

    paths = export_results(
        state,
        args.output_dir,
        args.stem,
        figure_format=args.figure_format,
        dpi=args.dpi,
    )

    if args.json:
        print(json.dumps(build_fit_summary(state), indent=2))
    else:
        print(format_report(state, paths))

    return 0


def _statistic_text(statistic) -> str:
    if statistic is None:
        return "-"

    return (
        f"{_number(statistic['mean'])} +/- {_number(statistic['std'])} "
        f"(min {_number(statistic['min'])}, max {_number(statistic['max'])})"
    )


def format_map_report(summary, paths) -> str:
    """Describe a 2D analysis and the written files as plain text."""
    data = summary["dataset"]
    fit = summary["fit"]
    settings = fit["settings"]

    lines = [
        f"Map: {data['size_x']} x {data['size_y']} pixels, "
        f"{data['points']} spectral points ({data['x_axis_unit']})"
    ]

    calibration = summary["calibration"]

    if calibration is None:
        lines.append("Calibration: none (raw axis)")
    else:
        lines.append(
            f"Calibration: {calibration['valid']} of {calibration['pixels']} pixels valid, "
            f"offset {_statistic_text(calibration['offset'])}"
        )

    lines.append(
        f"Model: {fit['model']}, region {_number(settings['roi_minimum'])} "
        f"to {_number(settings['roi_maximum'])}"
    )

    for peak in fit["peaks"]:
        counts = ", ".join(
            f"{name} {count}" for name, count in peak["status_counts"].items()
        )
        lines.append(f"{peak['label']}: {peak['valid_pixels']} valid pixels ({counts})")
        rejected = peak["status_counts"].get("low_r_squared", 0)

        if rejected > peak["valid_pixels"]:
            lines.append(
                f"  note: {rejected} pixels were rejected for low R squared; "
                "a lower limit (--fit-setting minimum_r_squared=0.4) keeps fits of weaker peaks"
            )

        for name in ("peak_position", "fwhm", "r_squared"):
            lines.append(f"  {name}: {_statistic_text(peak['statistics'][name])}")

        window = peak["fit_window"]

        if window["minimum"] is not None and window["maximum"] is not None:
            lines.append(
                f"  fit window: {_number(window['minimum']['mean'])} to "
                f"{_number(window['maximum']['mean'])}"
            )

        detection = peak["detection"]

        if detection is not None:
            lines.append(
                f"  pixels at or below q = {detection['q_limit']}: "
                f"{detection['pixels_at_or_below_q_limit']}"
            )

    lines += [f"Wrote {kind}: {path}" for kind, path in paths.items()]

    return "\n".join(lines)


def run_map2d(args) -> int:
    """Run the 2D map analysis described by the parsed arguments."""
    if (args.reference_position is None) != (args.reference_range is None):
        raise ValueError(
            "--reference-position and --reference-range must be given together."
        )

    files = (args.header, args.x_file, args.y_file)

    if args.input is not None and any(files):
        raise ValueError(
            "Give either a folder or --header, --x-file and --y-file, not both."
        )

    if args.input is None and not all(files):
        raise ValueError("Give a folder, or all of --header, --x-file and --y-file.")

    figure_format = args.figure_format or ("png" if args.quantity else None)

    # Anything the analysis prints goes to stderr, so --json stays clean.
    with contextlib.redirect_stdout(sys.stderr):
        if args.input is not None:
            dataset = load_map_folder(args.input, args.ordering)
        else:
            dataset = load_map(args.header, args.x_file, args.y_file, args.ordering)

        application, calibration_map = analyze_map(
            dataset,
            tuple(args.roi),
            known_reference_position=args.reference_position,
            reference_range=(
                None if args.reference_range is None else tuple(args.reference_range)
            ),
            peak_positions=args.peak or None,
            model_name=args.model,
            baseline_type=args.baseline,
            peak_direction=args.direction,
            settings=dict(args.fit_setting) or None,
        )

        paths = export_map_results(
            application,
            args.output_dir,
            args.stem,
            calibration_map,
            figure_format=figure_format,
            quantities=args.quantity or None,
            dpi=args.dpi,
        )

    summary = build_map_summary(application, calibration_map)

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_map_report(summary, paths))

    return 0


def run_synth(args) -> int:
    """Write the example data set described by the parsed arguments."""
    result = build_examples(args.output_dir, args.seed)

    print(
        f"Wrote {len(result['synthetic'])} synthetic files and "
        f"{len(result['placeholders'])} placeholder files under {args.output_dir}"
    )

    return 0


def run_validate(args) -> int:
    """Run the validation experiments described by the parsed arguments."""
    results = run_experiments(args.quick, args.seed)
    paths = write_results(results, args.output_dir, args.quick, args.seed)

    if not args.no_figures:
        for name, path in write_figures(results, args.output_dir).items():
            paths[f"figure_{name}"] = path

    paths["report"] = write_report(results, args.output_dir, args.quick, args.seed)

    print(format_results(results))
    print()
    print("\n".join(f"Wrote {name}: {path}" for name, path in paths.items()))

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spectramap-cli",
        description="Run SpectraMap analyses without the graphical interface.",
    )
    parser.add_argument(
        "--version", action="version", version=f"SpectraMap {__version__}"
    )

    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    fit = commands.add_parser(
        "fit1d",
        help="Correct the baseline of a 1D spectrum and fit its peaks.",
        description=(
            "Load two columns of a text file, optionally select a region, "
            "correct the baseline, fit peaks, and write the curves, the "
            "peak table and a JSON summary."
        ),
    )
    fit.add_argument("input", help="CSV, TXT, DAT, TSV, ASC or Excel file")
    fit.add_argument("--x-column", type=_column, default=0, help="position or name (default 0)")
    fit.add_argument("--y-column", type=_column, default=1, help="position or name (default 1)")
    fit.add_argument("--roi", type=float, nargs=2, metavar=("LOW", "HIGH"), help="fit only this X range")
    fit.add_argument(
        "--baseline", default="None",
        help="None, Linear, Polynomial or AsLS (default None)",
    )
    fit.add_argument(
        "--baseline-param", type=_key_value, action="append", default=[], metavar="KEY=VALUE",
        help="baseline option, for example degree=3 or lambda=1e6; repeatable",
    )
    fit.add_argument("--baseline-scope", choices=tuple(_SCOPES), default="full")
    fit.add_argument("--model", choices=FITTING_MODELS, default="Lorentzian")
    fit.add_argument("--fit-baseline", choices=BASELINE_FIT_MODES, default="Constant")
    fit.add_argument(
        "--peaks", type=_peak_count, default=1, metavar="N|auto",
        help="number of peaks, or auto for the automatic selection (default 1)",
    )
    fit.add_argument("--no-fit", action="store_true", help="stop after the baseline")
    fit.add_argument("--direction", choices=PEAK_DIRECTIONS, default=DEFAULT_PEAK_DIRECTION)
    fit.add_argument(
        "--fit-data", choices=tuple(_SOURCES), default="auto",
        help="data to fit; auto uses baseline-corrected data when a baseline is applied",
    )
    fit.add_argument(
        "--reference-position", type=float,
        help="known position of a reference line, for example 520.7; the axis is shifted so that the line sits there",
    )
    fit.add_argument(
        "--reference-range", type=float, nargs=2, metavar=("LOW", "HIGH"),
        help="raw-axis range that contains the reference line",
    )
    fit.add_argument("--output-dir", required=True, help="folder for the result files")
    fit.add_argument("--stem", help="file name prefix (default: the input file name)")
    fit.add_argument("--figure-format", choices=("png", "pdf", "svg"), help="also write the fit figure")
    fit.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="figure resolution")
    fit.add_argument("--json", action="store_true", help="print the JSON summary instead of the report")
    fit.set_defaults(handler=run_fit1d)

    maps = commands.add_parser(
        "map2d",
        help="Calibrate a 2D map, fit a target peak in every pixel and write maps and tables.",
        description=(
            "Load a spectral map (a folder with the header, X-axis and Y-data files, "
            "or the three files given explicitly), optionally calibrate every pixel "
            "against a reference line, test every pixel for a real peak in the region, "
            "fit the target peak(s), and write the fitted-parameter CSV, a JSON summary "
            "and, on request, heat-map figures."
        ),
    )
    maps.add_argument("input", nargs="?", help="folder with the three map files (found by content)")
    maps.add_argument("--header", help="header file (instead of a folder)")
    maps.add_argument("--x-file", help="spectral-axis file (instead of a folder)")
    maps.add_argument("--y-file", help="intensity file (instead of a folder)")
    maps.add_argument(
        "--ordering", choices=("spectrum_per_pixel", "spectral_point_per_scan"),
        default="spectrum_per_pixel", help="storage order of the intensity file",
    )
    maps.add_argument("--roi", type=float, nargs=2, required=True, metavar=("LOW", "HIGH"), help="spectral range of the peak(s)")
    maps.add_argument("--reference-position", type=float, help="known position of the calibration line, for example 520.7")
    maps.add_argument(
        "--reference-range", type=float, nargs=2, metavar=("LOW", "HIGH"),
        help="raw-axis range that contains the calibration line",
    )
    maps.add_argument(
        "--peak", type=float, action="append", default=[], metavar="POSITION",
        help="target peak position; repeatable (default: the strongest peak in the region)",
    )
    maps.add_argument("--model", choices=FITTING_MODELS, default="Lorentzian")
    maps.add_argument("--baseline", choices=BASELINE_FIT_MODES, default="Constant")
    maps.add_argument(
        "--fit-setting", type=_key_value, action="append", default=[], metavar="KEY=VALUE",
        help="fit setting, for example local_window_multiplier=1.5 or detect_before_fit=false; repeatable",
    )
    maps.add_argument("--direction", choices=PEAK_DIRECTIONS, default=DEFAULT_PEAK_DIRECTION)
    maps.add_argument("--output-dir", required=True, help="folder for the result files")
    maps.add_argument("--stem", help="file name prefix (default: the header file name)")
    maps.add_argument("--figure-format", choices=("png", "pdf", "svg"), help="also write heat-map figures")
    maps.add_argument(
        "--quantity", action="append", choices=tuple(QUANTITY_LABELS), default=[],
        help="quantity to draw; repeatable (implies png figures; default set when only a format is given)",
    )
    maps.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="figure resolution")
    maps.add_argument("--json", action="store_true", help="print the JSON summary instead of the report")
    maps.set_defaults(handler=run_map2d)

    synth = commands.add_parser(
        "synth",
        help="Write synthetic example data and empty folders for measured data.",
        description=(
            "Write synthetic Raman and PL spectra and a synthetic Raman map, each with its "
            "true parameters, plus empty folders (with READMEs to fill in) for measured data. "
            "Measured-data folders are never overwritten."
        ),
    )
    synth.add_argument("output_dir", help="folder to create or update, for example examples")
    synth.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed (default %(default)s)")
    synth.set_defaults(handler=run_synth)

    validate = commands.add_parser(
        "validate",
        help="Check the 2D analysis against synthetic maps with known truth.",
        description=(
            "Run reproducible accuracy experiments (recovery against noise, bias from a "
            "neighbouring peak, calibration accuracy, detection performance) on synthetic "
            "maps and write one CSV per experiment and a JSON summary."
        ),
    )
    validate.add_argument("--output-dir", required=True, help="folder for the result tables")
    validate.add_argument("--quick", action="store_true", help="use a small grid (about a minute less)")
    validate.add_argument("--seed", type=int, default=0, help="random seed (default %(default)s)")
    validate.add_argument("--no-figures", action="store_true", help="write the tables only")
    validate.set_defaults(handler=run_validate)

    return parser


def main(argv=None) -> int:
    """Entry point of the spectramap-cli command."""
    args = build_parser().parse_args(argv)

    try:
        return args.handler(args)
    except (SpectraMapError, ValueError, RuntimeError, OSError) as exc:
        print(f"spectramap-cli: error: {exc}", file=sys.stderr)

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
