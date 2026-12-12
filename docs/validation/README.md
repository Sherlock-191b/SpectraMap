# Validation of SpectraMap

This folder describes how the analysis is validated and holds the reference
run: the result tables (CSV), figures (PNG), `validation_report.md` and
`validation_summary.json`. The report names the version, the random seed and
the software environment of the run.

All validation spectra and maps are synthetic, so the true answer is known.
They are generated with the same code as `spectramap-cli synth`.

## Reproduce

    spectramap-cli validate --output-dir docs/validation --seed 0
    spectramap-cli validate --output-dir quick_check --quick

The full run takes a few minutes. `--quick` runs a small version of every
experiment in seconds. `--no-figures` writes the tables only.

## Experiments

- `recovery_vs_noise`: an isolated peak in a 2D Raman map against the noise level.
- `overlap_bias`: bias of a one-peak fit caused by a neighbouring line, for several distances and fit windows.
- `calibration_accuracy`: accuracy of the per-pixel axis calibration against a silicon reference line.
- `detection_performance`: power and false discoveries of the peak-evidence test.
- `r_squared_limit`: effect of the minimum R squared on the pixels that are accepted.
- `scenario_recovery`: 1D spectra of the sample types of the measured archive, fitted through the same workflow as `spectramap-cli fit1d`.
- `pl_resolution`: whether a two-peak fit can separate an exciton from a trion.
- `independent_comparison`: agreement with a plain scipy least-squares fit of the same points.
- `measured_recovery`: 1D spectra built from the widths, line height ratios and axis spacing of fits of six measured Raman spectra, over a range of signal-to-noise values. The measured spectra themselves are not part of the repository.
- `runtime_scaling`: time of the calibration and fit for several map sizes.

## Reading the tables

- `snr` is the line height divided by the standard deviation of the noise.
- `bias` is the systematic error (fitted minus true) and `rmse` the root-mean-square error.
- `fwhm_bias_percent` is the relative error of the fitted width.
- `reported_center_error` is the 1 sigma uncertainty that the fit reports for the position.
- `coverage_2sigma` is the fraction of repeats whose true error was within twice that uncertainty; about 0.95 is expected when the line model is right.
- `failures` counts repeats in which no fit with the right number of peaks was obtained.

`validation_report.md` repeats these descriptions next to every table and lists the known limitations.
