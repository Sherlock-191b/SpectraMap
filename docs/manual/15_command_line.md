# The command line

The program `spectramap-cli` runs the same analyses as the windows, without a graphical interface. Use it for scripts, for many files, and for analyses that you want to repeat exactly. The windows and the command line use the same code, so the same data and settings give the same numbers.

In the Windows and Linux archives, the program is in the folder `SpectraMap`, next to the graphical program: `spectramap-cli.exe` on Windows and `spectramap-cli` on Linux. Open a terminal in that folder to start it. If you installed SpectraMap from the source code, the command `spectramap-cli` is installed with the package, and `python -m spectramap.cli` starts the same program.

## Starting

Open a terminal in the folder with your data. These commands show the version and the list of commands.

```powershell
spectramap-cli --version
```

```text
SpectraMap 1.0.0
```

`spectramap-cli --help` lists the commands. `spectramap-cli COMMAND --help` lists the options of one command.

| Command | What it does |
|---|---|
| `fit1d` | Corrects the baseline of a 1D spectrum and fits its peaks. |
| `map2d` | Calibrates a 2D map, fits a target peak in every pixel and writes maps and tables. |
| `synth` | Writes the synthetic example data. |
| `validate` | Checks the 2D analysis against synthetic maps with known truth. |

A value that contains a space, such as `"Negative only"`, must be in quotation marks.

## fit1d: fit a spectrum

```powershell
spectramap-cli fit1d spectrum.csv --roi 365 425 --peaks 2 --output-dir results
```

The command loads two columns of a text file, selects a region, corrects the baseline, fits peaks, and writes the curves, the peak table and a JSON summary. The tutorial [Check the result on the command line](03_tutorial_1d.md#check-the-result-on-the-command-line) shows the report that it prints.

<!-- OPTIONS fit1d -->

| Option | Meaning | Default |
|---|---|---|
| `input` | The data file: CSV, TXT, DAT, TSV or ASC. The help text also mentions Excel, but Excel files are not supported yet. It is the first value after the command. | |
| `--x-column COLUMN` | The X column, by position or by name. | 0 |
| `--y-column COLUMN` | The Y column, by position or by name. | 1 |
| `--roi LOW HIGH` | Fits only this X range. | The whole spectrum |
| `--baseline METHOD` | The baseline correction applied to the data: None, Linear, Polynomial or AsLS. | None |
| `--baseline-param KEY=VALUE` | An option of the baseline correction, for example `degree=3` or `lambda=1e6`. Repeat it for several options. | |
| `--baseline-scope SCOPE` | Whether the correction is calculated on the whole spectrum (`full`) or on the region (`roi`). | full |
| `--model MODEL` | The peak shape: Lorentzian, Gaussian or Pseudo-Voigt. | Lorentzian |
| `--fit-baseline MODE` | The local baseline that is fitted together with the peaks: None, Constant, Linear or Quadratic. | Constant |
| `--peaks N` | The number of peaks, or `auto` for the automatic selection. | 1 |
| `--no-fit` | Stops after the baseline. | |
| `--direction DIRECTION` | Positive only, Negative only, or Positive and negative. | Positive only |
| `--fit-data SOURCE` | The data that is fitted: `raw`, `corrected` or `auto`. With `auto`, the baseline-corrected data is used when a baseline was applied. | auto |
| `--reference-position X` | The known position of a reference line, for example 520.7. The axis is shifted so that the line sits there. | |
| `--reference-range LOW HIGH` | The raw-axis range that contains the reference line. | |
| `--output-dir FOLDER` | The folder for the result files. It is required. | |
| `--stem NAME` | The beginning of the names of the result files. | The name of the input file |
| `--figure-format FORMAT` | Also writes the fit figure: `png`, `pdf` or `svg`. | No figure |
| `--dpi DPI` | The resolution of the figure. | 300 |
| `--json` | Prints the JSON summary instead of the report. | |



Two options are easy to mix up. `--baseline` corrects the data before the fit, like the group Baseline Correction of the 1D Plotter. `--fit-baseline` is the small local baseline that the fit adds under the peaks, like the setting Fit baseline of the group ROI Peak Fitting.

### Files that fit1d writes

| File | Content |
|---|---|
| `STEM_curves.csv` | The data and the fitted curves: the total fit, the residual and one column for each peak. The fit columns hold nan outside the region. |
| `STEM_peaks.csv` | One row for each fitted peak. |
| `STEM_summary.json` | Everything about the run, as described below. |
| `STEM_fit.png` | The figure, if you gave `--figure-format`. The extension follows the format. |

Both CSV files start with lines that begin with `#`. The curves file gives the application, the time of the export, the dataset, the number of points, the axis labels and the X range. The peaks file gives the application with its version, the time of the export, the dataset, the ROI, the model, the fit baseline and the peak direction.

<!-- COLUMNS _peaks.csv -->

| Column | Meaning |
|---|---|
| `peak` | The number of the peak. |
| `center` | The position of the peak. |
| `center_error` | The uncertainty of the position (one standard deviation). |
| `height` | The height above the baseline. |
| `height_error` | The uncertainty of the height. |
| `fwhm` | The full width at half maximum. |
| `fwhm_error` | The uncertainty of the width. |
| `area` | The area of the peak. |
| `area_error` | The uncertainty of the area. |
| `mixing` | The Lorentzian fraction. Empty unless the model is Pseudo-Voigt. |
| `mixing_error` | The uncertainty of the mixing. Empty unless the model is Pseudo-Voigt. |
| `polarity` | 1 for a peak that rises above the baseline. |

The summary file holds these parts.

| Key | Content |
|---|---|
| `application` | The name and the version of SpectraMap. |
| `exported` | The time of the export. |
| `dataset` | The name, the source file, the number of points, the labels and units of the axes and the X range. |
| `roi` | The region. |
| `baseline` | The baseline correction, or null. |
| `fit` | The model, the status, the number of peaks, the settings, the statistics, the warnings and the peaks. |
| `axis_calibration` | The shift of the axis, when a reference was used. |
| `processing_steps` | The steps in order: importing, selecting the region, fitting. |

The statistics are R², adjusted R², RSS, normalized RSS, RMSE, reduced chi-squared, AIC, AICc, BIC, Durbin-Watson, the noise estimate, the number of parameters and the degrees of freedom.

A fit that converges but fails its own checks is not an error. The command exits with code 0 and writes the files, and the report ends with lines that begin with Warning:. A region that lies outside the data stops the command with the message "The region of interest must cover a range of x values." See [Warnings about a 1D fit](16_understanding_results.md#warnings-about-a-1d-fit).



## map2d: fit a map

```powershell
spectramap-cli map2d map_folder --roi 390 420 --peak 404.5 --output-dir results
```

The input is a folder with the header, X-axis and Y-data files. SpectraMap finds them by their content. You can also give the three files explicitly. The command can calibrate every pixel against a reference line, tests every pixel for a real peak in the region, fits the target peaks and writes the fitted-parameter table, a JSON summary and, on request, heat-map figures. The tutorial [Check the result on the command line](04_tutorial_2d.md#check-the-result-on-the-command-line) shows the report.

<!-- OPTIONS map2d -->

| Option | Meaning | Default |
|---|---|---|
| `input` | The folder with the three map files. | |
| `--header FILE` | The header file, instead of a folder. | |
| `--x-file FILE` | The spectral-axis file, instead of a folder. | |
| `--y-file FILE` | The intensity file, instead of a folder. | |
| `--ordering ORDER` | The storage order of the intensity file: `spectrum_per_pixel` or `spectral_point_per_scan`. See [The data files](17_file_formats.md#the-data-files). | spectrum_per_pixel |
| `--roi LOW HIGH` | The spectral range of the peaks. | |
| `--reference-position X` | The known position of the calibration line, for example 520.7. | |
| `--reference-range LOW HIGH` | The raw-axis range that contains the calibration line. | |
| `--peak POSITION` | The position of a target peak. Repeat it for several peaks. | The strongest peak in the region |
| `--model MODEL` | Lorentzian, Gaussian or Pseudo-Voigt. | Lorentzian |
| `--baseline MODE` | The local baseline: None, Constant, Linear or Quadratic. | Constant |
| `--fit-setting KEY=VALUE` | A fit setting, for example `local_window_multiplier=1.5` or `detect_before_fit=false`. Repeat it for several settings. | |
| `--direction DIRECTION` | Positive only, Negative only, or Positive and negative. | Positive only |
| `--output-dir FOLDER` | The folder for the result files. It is required. | |
| `--stem NAME` | The beginning of the names of the result files. | The name of the header file |
| `--figure-format FORMAT` | Also writes heat-map figures: `png`, `pdf` or `svg`. | |
| `--quantity NAME` | A quantity to draw. Repeat it for several. It implies PNG figures. | peak_position, fwhm, peak_amplitude, r_squared |
| `--dpi DPI` | The resolution of the figures. | 300 |
| `--json` | Prints the JSON summary instead of the report. | |

The quantities are `peak_position`, `fwhm`, `peak_amplitude`, `peak_intensity`, `peak_area`, `fit_residual` and `r_squared`. The default set is used when you give only a format.



### Fit settings

The option `--fit-setting` changes one of the settings in this table. The values are the defaults of the program.

| Setting | Default | Meaning |
|---|---|---|
| `local_window_multiplier` | 3.0 | The fit window of a pixel extends this many peak widths to each side of the peak. |
| `minimum_r_squared` | 0.85 | Pixels whose R² is lower are rejected. A lower limit, such as 0.4, keeps the fits of weaker peaks. |
| `minimum_peak_prominence_ratio` | 0.05 | A candidate peak needs a prominence of at least this fraction of the highest value of the signal, and at least three times the noise. |
| `minimum_peak_width_points` | 1.5 | The narrowest peak, in spectrum points, that the detection accepts. |
| `minimum_local_fit_points` | 9 | A window with fewer points cannot be fitted. |
| `maximum_fev` | 4000 | The maximum number of function evaluations of one fit. The value 4000 belongs to the fast mode; without it the limit is 30000. |
| `fast_mode` | true | Uses the fast fit. The pixel window turns it off for **Refit with seeds**. |
| `store_fitted_curves` | true | Whether the fitted curve of each pixel is kept in the result map. |
| `return_fitted_curve` | true | Whether the fit of one spectrum returns its fitted curve. |
| `detect_before_fit` | true | Whether each pixel is tested for a real peak before it is fitted. |



### Files that map2d writes

| File | Content |
|---|---|
| `STEM_fit_map.csv` | One row for each pixel and peak. |
| `STEM_summary.json` | The settings, the calibration, the number of pixels in each status and statistics of the fitted quantities. |
| `STEM_QUANTITY.png` | One figure for each quantity, if you asked for figures. |

<!-- COLUMNS _fit_map.csv -->

| Column | Meaning |
|---|---|
| `x_index` | The column of the pixel, counted from 0. |
| `y_index` | The row of the pixel, counted from 0. |
| `x_position` | The X position of the centre of the pixel, in the scan unit of the map. |
| `y_position` | The Y position of the centre of the pixel. |
| `peak_position` | The fitted position of the peak. |
| `peak_amplitude` | The height of the peak above the baseline. |
| `peak_intensity` | The height of the fitted curve at the peak: the amplitude plus the baseline. |
| `fwhm` | The full width at half maximum. |
| `peak_area` | The area under the peak. |
| `fit_residual` | A measure of the misfit of the pixel. |
| `r_squared` | R squared of the fit. |
| `baseline_type` | The local baseline: Constant, Linear or Quadratic. |
| `baseline` | The baseline value. |
| `baseline_slope` | The slope of the baseline, for a Linear or Quadratic baseline. |
| `baseline_curvature` | The curvature of the baseline, for a Quadratic baseline. |
| `detected_peak_position` | The position found by the test for a peak, which starts the fit. |
| `initial_fwhm` | The starting width of the fit. |
| `fit_minimum` | The lower end of the fit window. |
| `fit_maximum` | The upper end of the fit window. |
| `fit_status` | The status of the pixel, for example valid or no_peak. |
| `fit_source` | How the result came about, for example automatic. |
| `calibration_state` | Whether the axis of the pixel is calibrated. |
| `mask_state` | Whether the pixel is masked. |
| `review_message` | The reason why the pixel was flagged, if it was. |
| `peak_position_error` | The uncertainty of the position. |
| `peak_amplitude_error` | The uncertainty of the amplitude. |
| `fwhm_error` | The uncertainty of the width. |
| `peak_area_error` | The uncertainty of the area. |
| `mixing` | The Lorentzian fraction, for the Pseudo-Voigt model. |
| `mixing_error` | The uncertainty of the mixing. |
| `peak_polarity` | 1 for a peak that rises above the baseline. |
| `detection_p_value` | The p-value of the test for a real peak in this pixel. |
| `detection_q_value` | The p-value adjusted for the false-discovery rate over the whole map. |

For a pixel without a peak, the fit columns are empty and `fit_status` says why. The heat-map editor exports a table with the same columns.

The file starts with the comment lines `# SpectraMap complete fitted-data export`, an empty comment line and `# Acquisition metadata:`. Then follow lines such as `# Scan size X: 16`, `# Scan size Y: 12`, `# Spectral points per spectrum: 521` and `# Scan width: 16.0 um`.

The summary of a map run has the parts `application`, `exported`, `dataset` (the size, the units and the three source files), `calibration` (the method, the number of pixels, the number of valid pixels and statistics of the offset) and `fit`. In `fit` you find the model, the settings and, for each peak, the counts of the statuses, the number of valid pixels and statistics of every quantity.



## synth: write the example data

```powershell
spectramap-cli synth examples
```

The command writes synthetic Raman and photoluminescence spectra and a synthetic Raman map, each with its true parameters, into the folder. Existing files in the folder are updated. Measured data in other folders is never touched. The option `--seed N` sets the random seed; the default is 2026. See [Example data](02_installation.md#example-data).

## validate: check the analysis

```powershell
spectramap-cli validate --output-dir validation --quick
```

The command runs reproducible accuracy experiments and writes one CSV table for each experiment, a JSON summary and a report. The experiments are:

- the recovery of an isolated peak against noise;
- the bias from a neighbouring peak;
- the accuracy of the calibration;
- the detection performance on synthetic maps;
- the effect of the minimum R²;
- the recovery in scenarios of Raman and PL spectra;
- the resolution of two PL lines;
- a comparison with an independent fit;
- the recovery on measured spectra;
- the run time against the size of the map.

| Option | Meaning | Default |
|---|---|---|
| `--output-dir FOLDER` | The folder for the result tables. | |
| `--quick` | Uses a small grid, which makes the run much shorter. | |
| `--seed N` | The random seed. | 0 |
| `--no-figures` | Writes the tables only. | |

The report `validation_report.md` records the version, the seed, the Python version, the platform and the versions of NumPy and SciPy, so that the run can be repeated.

In the validation run that is stored in `docs/validation`, a map of 16 × 12 pixels was calibrated and fitted in about 1.2 seconds, which is about 6 ms for each pixel. The time depends on your computer.



## Scripts

The option `--json` prints the summary instead of the report, so that another program can read it. In PowerShell:

```powershell
$result = spectramap-cli fit1d spectrum.csv --roi 365 425 --peaks 2 --output-dir results --json | ConvertFrom-Json
$result.fit.peaks
```

To fit many files, loop over them and give each its own folder:

```powershell
Get-ChildItem data\*.csv | ForEach-Object {
    spectramap-cli fit1d $_.FullName --roi 365 425 --peaks auto --output-dir "results\$($_.BaseName)"
}
```

The file `STEM_summary.json` of every run records the version of SpectraMap, the settings and the processing steps. Keep it with your results.

When a command fails, `spectramap-cli` prints a message that starts with `spectramap-cli: error:` to the error stream and exits with code 1. For a missing data file, the message says that the data file does not exist and names it. A command that succeeds exits with code 0. A mistake in the options is reported by the argument parser, which exits with code 2.

With `--json`, the standard output holds only the JSON document and the error stream stays empty. The files are still written.