# SpectraMap

<img src="docs/assets/app_icon.png" alt="SpectraMap icon" width="96">

**Fit Raman and photoluminescence spectra, map the results over 2D scans, and see how far every number can be trusted.**

![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg) [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25857718-blue.svg)](https://doi.org/10.5281/zenodo.25857718)

<!-- After the release, add the Zenodo DOI badge and the CI status badge here. -->

SpectraMap is a Python application for the quantitative analysis of 1D spectra and 2D spectral maps. It was developed for Raman and photoluminescence (PL) measurements of two-dimensional materials, for example MoS2 and WSe2 on SiO2/Si or on PDMS, with or without hBN, but it works on any X-Y spectrum that contains peaks.

Two front ends share one analysis code base:

- a **graphical application** (Qt) for interactive work, and
- a **command-line tool**, `spectramap-cli`, for scripts, batch processing and reproducible analyses.

Version 1.0.0 (release candidate).

> **Not a programmer?** Download the ready-to-run program for Windows or Linux from the [SpectraMap website](https://sherlock-191b.github.io/SpectraMap/). Unzip it and start `SpectraMap`; nothing needs to be installed. On macOS, or to use SpectraMap from Python, see [Installation](#installation).

## Contents

1. [What SpectraMap does](#what-spectramap-does)
2. [A tour of the application](#a-tour-of-the-application)
3. [Installation](#installation)
4. [Quick start: graphical application](#quick-start-graphical-application)
5. [Quick start: command line](#quick-start-command-line)
6. [Data formats](#data-formats)
7. [How the analysis works](#how-the-analysis-works)
8. [Validation and known limitations](#validation-and-known-limitations)
9. [Repository layout](#repository-layout)
10. [Testing](#testing)
11. [Citing SpectraMap](#citing-spectramap)
12. [Authors, data and acknowledgements](#authors-data-and-acknowledgements)
13. [Licence](#licence)

## What SpectraMap does

### 1D spectra

- Imports two-column text files (CSV, TXT, DAT, TSV, ASC), with or without a header row, or reads X and Y from two separate one-column files (text or Excel).
- Selects a region of interest (ROI) and removes a baseline (linear, polynomial or asymmetric least squares), over the whole spectrum or only the ROI.
- Fits one or more peaks with a Lorentzian, Gaussian or pseudo-Voigt model and an optional local baseline.
- Chooses the number of peaks automatically (one to five) by comparing models, or fits a number you set.
- Reports the position, height, width (FWHM) and area of every peak with their uncertainties, together with R squared, the residual, AIC, BIC and other fit statistics.
- Warns you in plain language when a fit should not be trusted.
- Shifts the axis so that a reference line, for example the silicon line at 520.7 cm⁻¹, sits at its known position.

### 2D maps

- Imports a map from its three files (header, spectral axis, intensity data); the files are recognised by their content.
- Calibrates the axis of every pixel against a reference line, so that laser or spectrometer drift does not blur the maps.
- Tests every pixel for a real peak, with control of the false-discovery rate, before fitting.
- Fits the target peak or peaks in every pixel and classifies each fit as valid or rejected, with the reason.
- Draws heat maps of the peak position, width, amplitude, intensity, area, residual and R squared, and exports them as images and tables.

### Trust and validation

- All results come with uncertainties and quality flags.
- The analysis is checked against synthetic spectra and maps whose true answer is known, against an independent least-squares fit, and against the signal-to-noise of real measurements. See [Validation and known limitations](#validation-and-known-limitations).

## A tour of the application

### Start

![The application at start-up](docs/images/01_start_window.png)

*The application opens with a choice between the 1D and the 2D workflow.*

### 1D spectra

![Importing a 1D spectrum](docs/images/02_1d_import_preview.png)

*Import a spectrum, choose the X and Y columns and inspect the whole measurement. The example is a synthetic Raman spectrum of MoS2 on SiO2/Si: the silicon line and the two MoS2 lines are visible.*

![ROI and baseline](docs/images/03_1d_roi_baseline.png)

*Select the region of interest and correct the baseline. The example is a synthetic spectrum of MoS2 on PDMS with a fluorescence background.*

![A two-peak fit](docs/images/04_1d_fit_two_peaks.png)

*Fit the peaks. The table lists the position, width, height and area of each peak with its uncertainty, and the residual shows how well the model describes the data.*

![Automatic peak-count comparison](docs/images/05_1d_deconvolution_auto.png)

*The deconvolution window fits one to five peaks, compares the models and recommends one. The example is a synthetic PL spectrum with exciton, trion and B-exciton components.*

![Deconvolution diagnostics](docs/images/06_1d_deconvolution_diagnostics.png)

*The peak parameters with their uncertainties, the reason every model was accepted or rejected, and the diagnostics of the recommended fit. Here the overlap of the trion and A-exciton peaks and the structure left in the residual are reported.*

![Exporting 1D results](docs/images/07_1d_export.png)

*Export the curves, the peak table and the figure.*

### 2D maps

![Importing a map](docs/images/08_2d_import_map.png)

*Import a map: the header, X-axis and intensity files are detected, and the map size and a spectrum preview are shown.*

![Axis calibration](docs/images/09_2d_calibration.png)

*Calibrate every pixel against a reference line such as the silicon line at 520.7 cm⁻¹.*

![Fit settings](docs/images/10_2d_fit_settings.png)

*Choose the region, the target peak, the model, the baseline and the quality limits.*

![Peak-position map](docs/images/11_heatmap_peak_position.png)

*Heat map of the fitted peak position.*

![Width map](docs/images/12_heatmap_fwhm.png)

*Heat map of the fitted peak width (FWHM).*

![Quality map](docs/images/13_heatmap_r2_status.png)

*Heat map of R squared, or of the pixel status, with rejected pixels visible.*

![Single-pixel fit](docs/images/14_heatmap_pixel_fit.png)

*Select a pixel to see its spectrum and fit.*

![Style and export](docs/images/15_heatmap_style_export.png)

*Adjust the appearance of a map and export it.*

### The same analyses from the command line

![Figure written by fit1d](docs/images/16_cli_fit1d_figure.png)

*The figure written by `spectramap-cli fit1d` for the example spectrum.*

![Map written by map2d](docs/images/17_cli_map_position.png)

*The peak-position map written by `spectramap-cli map2d`.*

## Installation

**Requirements.** Python >=3.11. SpectraMap was developed and tested interactively on Windows 11 with Python 3.14. The automated test suite runs on every push on Windows and Ubuntu with Python 3.11, 3.12, 3.13 and 3.14. The runtime dependencies, installed automatically, are: PySide6, matplotlib, numpy, pandas, scipy, openpyxl and xlrd.

```bash
git clone https://github.com/Sherlock-191b/SpectraMap.git
cd SpectraMap
python -m venv .venv
```

Activate the environment (Windows PowerShell: `.venv\Scripts\Activate.ps1`; Linux and macOS: `source .venv/bin/activate`), then install:

```bash
pip install .
```

Check the installation:

```bash
spectramap-cli --version
```

Start the graphical application with:

```bash
spectramap
```

For development, install in editable mode together with the test tools: `pip install -e ".[test]"`.

## Quick start: graphical application

### 1D spectra

1. Start the application and choose the 1D workflow (screenshot 01).
2. Import a file, choose the X and Y columns, and inspect the spectrum (02). The folder `examples/synthetic/raman_1d/` has ready-made spectra.
3. Select an ROI around the peaks you want to fit. If the background is sloped or curved, correct the baseline first (03).
4. Choose the peak model, the local baseline and the number of peaks, then run the fit (04).
5. For overlapping peaks, open the deconvolution window. Use *Auto Select 1-5 Peaks* to compare models and *Accept Recommended Result* to take the recommendation, or *Manual Peak Count* to set the number yourself (05, 06).
6. Read the peak table, the residual and any warnings, then export the results (07).

### 2D maps

1. Choose the 2D workflow and import a map folder (08). The folder `examples/synthetic/raman_map_2d/mos2_on_sio2/` is a ready-made example.
2. If the axis drifts from pixel to pixel, calibrate against a reference line (09).
3. Set the region, the target peak and the quality limits (10), then run the fit.
4. Open the heat maps (11, 12), check the quality map (13) and inspect single pixels (14).
5. Adjust the style and export the maps and the tables (15).

## Quick start: command line

Every command writes its results to the folder given with `--output-dir`. Use `--help` after any command for all options.

### Fit a 1D spectrum

```bash
spectramap-cli fit1d examples/synthetic/raman_1d/mos2_on_sio2.csv \
    --roi 360 430 --peaks 2 --fit-baseline Linear \
    --output-dir results/mos2 --figure-format png
```

It writes the curves, the peak table with uncertainties, a JSON summary and the figure, and prints a report. Use `--peaks auto` to let SpectraMap choose the number of peaks. The report ends with a warning for every result that should not be trusted, for example when the region contains no peak:

```bash
spectramap-cli fit1d examples/synthetic/raman_1d/mos2_on_sio2.csv \
    --roi 430 480 --peaks 1 --fit-baseline Linear --output-dir results/no_peak
```

```text
Warning: 1 component(s) lie too close to an ROI boundary.
Warning: The fit is classified as invalid.
Warning: R squared 0.124 is below 0.85.
Warning: Peak 1: the FWHM uncertainty is 134% of the width.
Warning: Peak 1: the height is 3.0 times the noise level, below 5.
```

To correct a constant axis offset first, give the reference line:

```bash
spectramap-cli fit1d my_spectrum.txt --roi 360 430 --peaks 2 \
    --reference-position 520.7 --reference-range 500 540 --output-dir results/calibrated
```

The axis is shifted so that the line fitted in `--reference-range` sits at `--reference-position`. The shift is printed and recorded in the JSON summary; your file is not changed.

### Fit a 2D map

```bash
spectramap-cli map2d examples/synthetic/raman_map_2d/mos2_on_sio2 \
    --roi 390 420 --reference-position 520.7 --reference-range 505 535 \
    --peak 404.5 --quantity peak_position --quantity fwhm \
    --output-dir results/map
```

It writes the fitted parameters of every pixel (CSV), a JSON summary and, on request, heat-map figures. Settings such as the minimum R squared are changed with `--fit-setting KEY=VALUE`, for example `--fit-setting minimum_r_squared=0.4`.

### Create synthetic data and run the validation

```bash
spectramap-cli synth --help
spectramap-cli validate --output-dir validation_run --quick
```

`synth` creates synthetic spectra and maps with a known truth. `validate` runs the validation experiments and writes tables, figures and a Markdown report (see [Validation](#validation-and-known-limitations)).

## Data formats

**1D spectra.** Two columns of numbers separated by tabs, commas or spaces, with or without a header row. In the graphical application, X and Y can also be read from two separate one-column files, in text or Excel format (.xlsx, .xls, .xlsm). For any other Excel table, save the sheet as CSV first. The X column is sorted on import. Repeated X values are reported, with the option to average them, because they usually mean a damaged or concatenated file.

**2D maps.** Three files in one folder: a header file that describes the map, a file with the spectral axis, and a file with the intensities. The files are recognised by their content. Two storage orders of the intensity file are supported, one spectrum per pixel or one spectral point per scan position.

**Examples.** `examples/synthetic/` holds synthetic spectra and maps together with a JSON file that states the true parameters of each. `examples/experimental/` holds measured Raman and PL spectra and maps; its README lists every file.

## How the analysis works

### 1D fits

Peaks are modelled by a Lorentzian, a Gaussian or a pseudo-Voigt function, all written in terms of the position, height and full width at half maximum (FWHM). A constant, linear or quadratic local baseline can be fitted together with the peaks. The parameters are found by non-linear least squares, and their uncertainties come from the covariance of the fit. Peaks can be positive, negative, or both.

For each fit SpectraMap reports R squared, the residual sum of squares and RMSE, the reduced chi-squared, AIC, BIC and the Durbin-Watson statistic of the residuals.

**Automatic peak count.** Models with one to five peaks are fitted from several starting points. The selection starts at one peak and adds one peak at a time. A larger model is accepted only if it passes all of the following tests, and the first model that fails ends the search:

- It contains no weak, edge, too narrow or too broad component.
- The BIC improves by at least 10, and the simpler model does not already fit to within the noise.
- The weakest peak is at least five times the noise, which is estimated from the second differences of the data, and every height is at least three times its uncertainty.
- Unless the added peak is at least 1.5 linewidths from every other peak, it removes at least half of the misfit that remains above the noise, and its improvement is at least twice that of the still larger models. This limits extra peaks that compensate for a wrong line shape, but it cannot rule them out (see the limitations below).
- Two components closer than 0.75 linewidth must be at least 0.5 linewidth apart, with centres that differ by at least three standard errors.

The last accepted model is recommended, and the reason for each rejected model is shown.

**Review warnings.** `fit1d` adds a warning when the fit is classified as invalid, when R squared is below 0.85, when the uncertainty of a width is more than 30% of the width, or when a peak is lower than five times the noise level, which is estimated from the point-to-point scatter of the residual.

### 2D maps

1. **Calibration (optional).** In every pixel the reference line is fitted and the axis is shifted so that the line sits at its known position.
2. **Peak evidence.** Every pixel is tested for a real peak in the region. The tests are controlled for the false-discovery rate, so that a map of noise does not fill with spurious peaks.
3. **Fitting.** The target peak is fitted in a local window around it. Each fit is classified as valid or rejected, with the reason (no peak, low signal, invalid parameters, failed fit or low R squared). By default a fit needs R squared of at least 0.85 and a peak at least three times the local noise.
4. **Maps and tables.** Valid pixels are drawn in the heat maps; all pixels, with their status, are in the CSV.

## Validation and known limitations

The analysis is checked with synthetic data whose true answer is known. The results, tables and figures are in [`docs/validation/`](docs/validation/README.md); the report [`validation_report.md`](docs/validation/validation_report.md) lists every experiment with its table.

| Experiment | Question |
|---|---|
| `recovery_vs_noise` | How accurately is an isolated peak recovered in a map as the noise grows? |
| `overlap_bias` | How much does a neighbouring line bias a one-peak fit? |
| `calibration_accuracy` | How accurate is the per-pixel axis calibration? |
| `detection_performance` | How many real peaks does the peak-evidence test find, and how many false ones? |
| `r_squared_limit` | What does the minimum R squared do to accepted pixels? |
| `scenario_recovery` | How accurate are 1D fits for the sample types of the measured archive? |
| `pl_resolution` | When can an exciton and a trion be separated? |
| `independent_comparison` | Do the fits agree with a plain least-squares fit of the same points? |
| `measured_recovery` | How accurate are 1D fits at the signal-to-noise of real measurements? |
| `runtime_scaling` | How long do the calibration and the fit take? |

![Accuracy at the signal-to-noise of real spectra](docs/validation/measured_recovery.png)

*Position error, width bias and the coverage of the reported uncertainties for spectra built from real measurements. The shaded band is the signal-to-noise range of the measured spectra.*

**Known limitations**

- The reported uncertainties are statistical. They do not include the error that arises when the true line shape differs from the fitted model.
- Automatic peak-count selection assumes that the chosen line shape is right. In a synthetic test with one to three Lorentzian, Gaussian or pseudo-Voigt peaks (signal-to-noise ratios of 30 and 1000), the recommended count was never too high when the fitted shape matched the data (0 of 72 spectra), and it was too high in 8 of 48 spectra when it did not. A single Gaussian line fitted with Lorentzians was reported as two components every time. Peaks 0.6 linewidths apart, and three unequal Gaussian or pseudo-Voigt peaks one linewidth apart, are often reported with fewer peaks than are present. When two selected components of similar width lie within about 0.7 linewidths of each other, repeat the fit with the pseudo-Voigt model and compare the two. [examples/selection_line_shape_check.py](examples/selection_line_shape_check.py) repeats the test (a few minutes).
- A single-peak fit of a PL band that consists of an exciton and a trion is biased by a few meV, because the band is not one Lorentzian.
- A two-peak fit separates an exciton from a trion reliably only when their separation is at least about one linewidth. Closer pairs can give a wrong trion position without any failure being reported.
- Peaks lower than about five times the residual noise give unreliable widths and positions; `fit1d` warns about them.
- A strongly overlapping neighbour biases the width of a one-peak fit, especially with a wide fit window.
- A constant axis offset between spectra is removed only if you give a reference line.

## Repository layout

```text
src/spectramap/
    core/                             data models, constants, errors
    data/                             file readers and validators
    analysis/                         baselines, peak models, fitting, quality control, calibration
    export/                           tables, figures and summaries
    visualization/                    map figures and quantity labels
    resources/                        the application icon
    gui/                              the Qt application
    workflows/                        the 1D and 2D analyses without the interface
    cli.py                            the command-line tool
    validation*.py, synthetic_*.py    synthetic data and the validation
tests/                                the test suite
examples/                             synthetic example data, measured data, and the line-shape check
docs/                                 images and validation results
tools/                                the script that generates the application icon
main.py                               starts the application from a source checkout
```

## Testing

```bash
pip install -e ".[test]"
pytest --cov=spectramap --cov-report=term-missing
```

The test suite has more than 5,000 tests and covers 100% of the statements of the package. The tests of the graphical interface run offscreen and need no display. How to reproduce the tests, the example results and the clean-wheel check is described in [docs/TEST_RUN.md](docs/TEST_RUN.md).

## Citing SpectraMap

If you use SpectraMap in your work, please cite the paper that describes it and the archived release:

- *[Paper reference: to be added]*
- *[Software archive DOI (Zenodo): to be added]*

A `CITATION.cff` file with the same information is part of the repository.

## Authors, data and acknowledgements

| Author | Contribution | Profile | Contact |
|---|---|---|---|
| Sanju S Pillai | Software design and implementation; experimental data acquisition | [ORCID 0009-0001-4682-094X](https://orcid.org/0009-0001-4682-094X) | sanjusp@iitk.ac.in |
| Sudipta Dubey | Original idea | [Google Scholar](https://scholar.google.com/citations?user=CQAVNBoAAAAJ) | sudiptad@iitk.ac.in |

**Acknowledgements.** Renaissance Hansda acquired part of the experimental data and tested the graphical interface.

**Measured data.** [Instrument specification: spectrometer, laser wavelength, grating, objective and acquisition settings: to be added]

**Funding.** This work was supported by the Department of Science and Technology (DST), Government of India, project number DST/PHY/2024568.

## Licence

Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey. SpectraMap is free software: you can redistribute it and modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License or, at your option, any later version. It is distributed without any warranty. See [LICENSE](LICENSE).
