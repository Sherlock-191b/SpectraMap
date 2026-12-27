# The Selected pixel spectrum window

The window **Selected pixel spectrum** shows the fit of one pixel of a map: the spectrum, the fitted curve, a zoom on the target peak and the residual. It also lets you review the pixel, refit it with your own starting values, mask it or restore the automatic fit. It opens when you double-click a pixel in the [heat-map editor](09_heatmap_editor.md#the-heat-map-editor), or choose **Show pixel spectrum…** from the right-click menu of a pixel.

<!-- the heat-map editor is linked in the first paragraph -->

## The window

- **The plot** has three panels: the fit in the whole region, a zoom on the selected peak and the residual. They are described below.
- **The buttons for saving** are above the panels.
- **The column on the right** holds the groups **Review and manual actions**, **Seed and refit** and **Fitted parameters**, in this order, with the view and fill controls between the last two, and the group **Pixel information**.

![The Selected pixel spectrum window for a valid pixel](images/10_01_pixel_window_valid.png)

*Figure 10.1. The Selected pixel spectrum window for a valid pixel. Red: the plots and the table of the fitted parameters. Yellow: the review and manual actions. Green: the seed and refit group. The group Pixel information is not visible in this picture.*

Below the plots, the buttons **Save Full Spectrum...**, **Save Zoomed Spectrum...** and **Save Residual Spectrum...** are in one row, and **Export Zoomed Spectrum CSV...** and **Export Full Spectrum CSV...** in a second row.

### The three panels

| Panel | Shows |
|---|---|
| Fit in the region | The raw data as black dots with a dotted line, and the fitted curve of the selected peak as a red line. |
| Zoom | The selected peak between its fitted position minus 3 FWHM and its fitted position plus 3 FWHM. |
| Residual | The difference between data and fit for the selected peak, across the region, with a zero line. |

If the pixel has no usable fit, the zoom and the residual panel show a message instead of a curve.

## Pixel information

| Control | Shows |
|---|---|
| Pixel information | The row and column of the pixel, its X and Y position on the map, whether its axis is raw or calibrated, and whether the pixel is masked. |
| Fit status | The status of the fit, for example valid, no peak or low R². |
| Review | The reason why the pixel was flagged, or "Review: no rejection message." if there is none. |

The status values are listed in the chapter on warning messages.

### What the review message says

| Message | Meaning |
|---|---|
| This pixel was skipped during pre-screening because no local signal was found above noise. | The pixel was not fitted. Use **Refit with seeds** to force a fit. |
| No statistically significant peak was found in the ROI for this pixel, so it was left blank. | The test for a real peak failed. Use **Run trial fit** or **Refit with seeds** to force a fit. |
| The fit quality (R²) is below the configured minimum. | The fit converged but describes the data poorly. Use **Refit with seeds** to try different starting values. |

## Fitted parameters

The table **Fitted parameters** has the columns **Parameter** and **Value**. It lists the fitted values of the selected peak. Select rows and press Ctrl+C to copy them as tab-separated text.

The table lists, in this order, Peak position, Peak amplitude, Peak intensity, FWHM, Peak area, Fit residual and R². A value with a known uncertainty is written as the value, then ±, then the uncertainty. For Pseudo-Voigt maps a row Mixing (Lorentzian fraction) follows, and a row Peak type says Peak or Dip.

## Review and manual actions

The buttons that act on the pixel are these.

| Control | Effect |
|---|---|
| **Mask pixel** | Excludes the pixel from the map. The same button then unmasks it. The summary of the quality filters in the heat-map editor counts the masked pixels. |
| **Restore automatic fit** | Returns to the original automatic result of the pixel and removes the mask. |
| **Run trial fit** | Fits the pixel again with the current analysis settings and starting values estimated from the half-height points of the peak. The result is only a trial. |
| **Accept trial fit** | Stores the trial result in the map. Available after a trial fit. |
| **Cancel trial fit** | Throws the trial away and restores the previous result. Available after a trial fit. |

The group **Review and manual actions** helps you to go through all flagged pixels.

| Control | Effect |
|---|---|
| **◀ Previous flagged** | Jumps to the previous flagged pixel of the map, row by row, and starts again at the end. |
| **Next flagged ▶** | Jumps to the next flagged pixel. |
| **Go to next flagged pixel after Accept** | After **Accept trial fit**, jumps on to the next flagged pixel. |

## Seed and refit

If an automatic fit is poor, you can give the fit your own starting values.

| Control | Effect | Range |
|---|---|---|
| **Center** | The starting position of the peak. | Any value, 6 decimals |
| **FWHM** | The starting width of the peak. | Above 0, 6 decimals |
| **Amplitude** | The starting height of the peak. | Any value, 6 decimals |
| **Fix center** | Holds the position at the seed value. | |
| **Fix FWHM** | Holds the width at the seed value. | |
| **Fix amplitude** | Holds the height at the seed value. | |
| **Use current fit as seed** | Copies the position, width and amplitude of the current fit into the three fields. | |
| **Refit with seeds** | Fits the pixel again with these values. | |
| **Refit skipped pixel** | Ignores the pre-screening and forces a fit. Shown for deconvolution maps. | |
| **Reset to automatic fit** | Restores the automatic result of the pixel. Shown for deconvolution maps. | |

A typical use is to click **Use current fit as seed**, change the width or fix the position, and click **Refit with seeds**.

For a single-peak map, **Refit with seeds** does not store the result at once. Like **Run trial fit**, it shows a trial that you keep with **Accept trial fit** or throw away with **Cancel trial fit**. It starts from the seeds that you entered and allows up to 30000 evaluations.

### Deconvolution maps

When the map comes from the deconvolution workflow, the window also shows the checkbox **Show component legend** and the group **Visible components**, which has one checkbox for each component. They show or hide curves without refitting.

## Saving and exporting

| Control | Effect |
|---|---|
| **Save Full Spectrum...** | Saves the panel with the fit in the whole region as an image. |
| **Save Zoomed Spectrum...** | Saves the zoom panel as an image. |
| **Save Residual Spectrum...** | Saves the residual panel as an image. |
| **Export Zoomed Spectrum CSV...** | Saves the zoom range of the selected peak as a table. The suggested name is `pixel_r{row}_c{column}_zoomed_spectrum.csv`. |
| **Export Full Spectrum CSV...** | Saves the region with the raw data, the fit of the selected peak and the residual. The suggested name is `pixel_r{row}_c{column}_roi_fitted_spectrum.csv`. |

Both tables start with lines that describe the pixel and the fit. If an export fails, the reason appears in the status bar.

Both files begin with lines that start with #. They give the input dataset (scan size, spectral points, scan width and height, origin and units), the three source files, the pixel (row, column and position), the selected peak with its fit (model, baseline, status, calibration and mask state, positions, amplitude, FWHM, area, fit range, RMSE and R²) and the meaning of the columns. Three empty lines follow, and then the columns spectral_x, raw_data, fitted_curve and residual. The files are written as UTF-8 with a signature.

The three buttons that save an image write the panel at 300 dpi. The dialog is titled "Save spectrum image".


## Messages

| Message | Meaning |
|---|---|
| Review: no rejection message. | The pixel was not flagged. |
| Fit status: valid | The fit of the pixel is accepted. |