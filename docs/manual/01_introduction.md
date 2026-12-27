# Introduction

SpectraMap is an application for the quantitative analysis of 1D spectra and 2D spectral maps. It was developed for Raman and photoluminescence (PL) measurements of two-dimensional materials such as MoS2 and WSe2 on SiO2/Si or on PDMS, with or without hBN, and it works on any X-Y spectrum that contains peaks. This manual assumes that you know these measurements; it explains the program.

## What SpectraMap does

- **1D spectra.** Import a spectrum, select a region of interest (ROI), remove a baseline and fit one or more peaks with a Lorentzian, Gaussian or pseudo-Voigt model. SpectraMap can choose the number of peaks (one to five) by comparing models. Every peak is reported with its position, height, width (FWHM) and area, each with an uncertainty, and a plain-language warning appears when a fit should not be trusted.
- **2D maps.** Import a map, calibrate the spectral axis of every pixel against a reference line, test every pixel for a real peak, fit the target peak in every pixel and draw heat maps of the fitted quantities. Flagged pixels can be reviewed, refitted, masked or rescued.
- **Results you can check.** Every number comes with an uncertainty and a quality flag, and the analysis is validated against synthetic data whose true answer is known.

## Three ways to use it

| Way | Use it for | How to start |
|---|---|---|
| 1D workspace | A single spectrum: ROI, baseline, peak fit, deconvolution, overlays | Start SpectraMap and click **Open 1D Plotter** |
| 2D workspace | A spectral map: calibration, per-pixel fit, heat maps, pixel review | Start SpectraMap and click **Open 2D Plotter** |
| Command line | Scripts, batch processing and reproducible analyses | Run `spectramap-cli` in a terminal |

All three use the same analysis code, so the same data and settings give the same numbers.



## How this manual is organised

- **Part A, Getting started:** this introduction, the installation, and two tutorials that take you from a file to a result.
- **Part B, The windows:** one chapter for each window. Each chapter lists its tasks as numbered steps and describes every control with its default and range.
- **Part C, Common tools:** the tools that several windows share, such as zooming, figure appearance and exporting. They are described once, and every window refers to them.
- **Part D, The command line:** every command and option, the files that are written, and recipes for batch processing.
- **Part E, Understanding and trusting results:** how the analysis works and when a result should not be trusted.
- **Part F, Reference:** tables of defaults, file formats, warning messages and troubleshooting, and the index.



If you want a first result quickly, follow the two tutorials. If you want to know what one control does, look it up in the index at the back.

## Conventions

- **Bold** text is a label that you see on the screen: a button, a checkbox, a group, a table column or a menu entry. It is written exactly as it appears.
- `Monospace` text is a file name, a folder name, a command or a value that you type.
- Keys are written like Ctrl+V.
- Boxes carry a **Note**, a **Tip** or a **Warning**. A warning is about a result that could mislead you.
- A reference such as "section 4.2, page 31" is a link in the PDF: click it to jump there.
- Raman shifts are in cm⁻¹ (shown as 1/cm in map headers). PL spectra are in eV unless the file is in nm.
- The numbers in the tutorials were produced with SpectraMap 1.0.0 on the example data, so you can compare them with your own.

## Key terms

| Term | Meaning |
|---|---|
| **ROI** | Region of interest: the X range that is selected for the baseline and the fit. |
| **Baseline** | The smooth background under the peaks. It is either removed first (baseline correction) or fitted together with the peaks (local baseline). |
| **FWHM** | The full width at half maximum of a peak. |
| **R²** | R squared: how much of the variation of the data the fit explains. SpectraMap flags fits below 0.85 by default. |
| **Uncertainty (±)** | One standard deviation, taken from the covariance of the least-squares fit. It is statistical: it does not include the error that arises when the true line shape differs from the model. |
| **Calibration** | Shifting the spectral axis so that a reference line, for example the silicon line at 520.7 cm⁻¹, sits at its known position. In a map this is done for every pixel. |
| **Pixel status** | The outcome of a pixel fit, for example valid, no peak or low signal. Only valid pixels are drawn in the heat maps. |
| **q** | The false-discovery limit of the peak-evidence test in a map. The default is 0.01. |
| **Deconvolution** | Fitting several overlapping peaks together. |
| **Seed** | A starting value of a fit parameter: centre, height, FWHM or mixing. |

> **Warning.** The uncertainties that SpectraMap reports are statistical. A peak can have a very small uncertainty and still be wrong if the line shape of the model does not match the data. The chapter on trusting results explains when this happens.