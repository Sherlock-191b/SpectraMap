# Reviewing and refitting flagged pixels

A map always has pixels that did not give a valid fit: pixels without a peak, pixels where the fit failed and pixels with a poor R². The dialog **Review and refit flagged pixels** lets you refit many of them in one batch and, for single-peak maps, rescue weak peaks. You open it with **Review and refit flagged pixels...** in the [heat-map editor](09_heatmap_editor.md#the-heat-map-editor). Every batch can be undone.

![The window Review and refit flagged pixels, opened over the heat-map editor](images/11_01_review_and_refit_dialog.png)

*Figure 11.1. The window Review and refit flagged pixels, opened from the heat-map editor. The upper red box marks the button that opens it. The lower red box marks the button Rescue weak peaks.*

## Refit by status

The table lists the review statuses and the number of pixels that have each of them.

| Column | Meaning |
|---|---|
| **Refit** | A checkbox. Tick the statuses that you want to refit. |
| **Status** | The status of the pixels. |
| **Pixels** | How many pixels have this status. |
| **Meaning** | What the status means. |

These are the statuses.

| Status | Meaning | Ticked at first |
|---|---|---|
| low_r_squared | The fit converged but R² is below the minimum. | Yes |
| fit_failed | The fit window was too small or the fit did not converge. | Yes |
| failed | A deconvolution fit did not converge. | Yes |
| invalid_parameters | The fit gave non-physical parameters. | Yes |
| low_signal | The peak amplitude is below the minimum. | Yes |
| no_peak | There is no statistically significant peak or component in this pixel. | No |
| skipped | The pixel was excluded before fitting, for example because its calibration was not accepted. | No |

| Control | Effect | Default | Choices |
|---|---|---|---|
| **Skip masked pixels** | Leaves masked pixels out of the batch. | On | On or off |
| **Method** | How each pixel is refitted. | Neighbour-seeded refit (recommended) | Neighbour-seeded refit (recommended), Wider fitting window, Neighbour-seeded, then wider window |
| **Refit selected pixels** | Refits all pixels with the ticked statuses. | | |
| **Undo last batch** | Restores the results from before the last batch. Available after a batch or a rescue. | | |
| **Close** | Closes the dialog. | | |

Each pixel is refitted starting from its nearest valid neighbours. A pixel is replaced only if the new fit is valid; all others keep their previous result. A line at the bottom reads, for example, "124 of 192 pixels are valid. 68 are flagged."

While the batch runs, a progress window **Batch refit** with the text "Refitting flagged pixels..." has a **Cancel** button.

## Rescue weak peaks

The group **Rescue weak peaks (no peak / low signal pixels)** fits the pixels that the statistical screening rejected. It uses the target position and the typical width of the valid pixels. A fit is kept only if it passes every limit below. Rescued pixels are marked weak_peak, and the rescue can be undone.

| Control | Effect | Default | Range |
|---|---|---|---|
| **Minimum height** | The lowest peak height that is accepted. A slider and a number field move together. | | 0 up to the spread of the spectra inside the ROI |
| **Minimum height / noise** | The lowest ratio of the peak height to the noise. | 3.0 × noise | 0 to 50 |
| **Position tolerance** | How far the fitted position may be from the target. | 1.0 × FWHM | 0.1 to 5 |
| **Rescue weak peaks** | Runs the rescue. | | |

The group is available for single-peak maps only. For other maps, it is switched off and its tooltip says "Weak-peak rescue is available for single-peak maps."

A progress window "Rescuing weak peaks..." has a **Cancel** button. If there is nothing to rescue, the summary reads "No no-peak or low-signal pixels to rescue." If the map has no valid pixels from which the typical width could be learned, it reads "Nothing was attempted. The map needs valid pixels so the typical peak width can be learned from them."

> **Warning.** A rescued peak is, by definition, one that failed the statistical test of the map. Its position and width are less certain than those of a valid pixel. Keep the marker weak_peak when you report numbers, and do not mix rescued pixels with valid ones without saying so.

A note above the controls reads, for example, "Typical noise 4.2; 3 x noise = 12.6. Slider range: 0 to 640 (spread of the spectra inside the ROI)." If the noise cannot be estimated, it reads "Typical noise could not be estimated."

The minimum height starts at 0. On the synthetic example maps, the rescue adds almost no pixels. On measured maps, it can recover pixels that carry a small peak and give a good fit.

## Messages

| Message | Meaning |
|---|---|
| Tick at least one status. | No status is ticked. A dialog titled "Nothing selected" shows this message. |
| No pixels match the selection. | None of the ticked statuses occurs in the map, or all those pixels are masked. |
| No no-peak or low-signal pixels to rescue. | The map has none. |
| Nothing was attempted. | The rescue needs valid pixels. |