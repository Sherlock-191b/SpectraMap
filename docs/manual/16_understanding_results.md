# Understanding the results

This chapter explains the labels, warnings and numbers that SpectraMap gives with a fit, so that you can decide whether to trust a result.

## The status of a pixel

Every pixel of a map gets a status. It appears in the Selected pixel spectrum window as "Fit status", in the column `fit_status` of the exported table, and in the counts of the quality filters.

| Status | Meaning | Can be refitted in the review dialog |
|---|---|---|
| `valid` | The fit was accepted. | No |
| `no_peak` | No statistically supported peak or component was found. | Yes, but not ticked at first |
| `low_signal` | The peak amplitude is below the minimum. | Yes |
| `fit_failed` | The fit window was too small, or the fit did not converge. | Yes |
| `invalid_parameters` | The fit gave non-physical parameters. | Yes |
| `low_r_squared` | The fit converged, but R² is below the minimum. | Yes |
| `failed` | A deconvolution fit did not converge. | Yes |
| `skipped` | The pixel was excluded before fitting, for example because its calibration was not accepted. | Yes, but not ticked at first |
| `calibration_unavailable` | The calibration could not be applied. | No |

In the dialog for refitting, the statuses `low_r_squared`, `fit_failed`, `failed`, `invalid_parameters` and `low_signal` are ticked at first. See [Reviewing and refitting flagged pixels](11_review_and_refit.md#reviewing-and-refitting-flagged-pixels).

A pixel with `no_peak` is not an error. It means that the test found no peak that stands out from the noise. The pixel window explains why, and you can still force a fit there. See [The Selected pixel spectrum window](10_pixel_window.md#the-selected-pixel-spectrum-window).

Every status except `valid` and `calibration_unavailable` counts as flagged. The review dialog counts them, and the two flagged-pixel buttons of the Selected pixel spectrum window step through them.

The dialog for refitting shows these descriptions next to the statuses.

| Status | Message |
|---|---|
| `low_r_squared` | Fit converged but R² is below the minimum |
| `fit_failed` | Fit window too small or fit did not converge |
| `failed` | Deconvolution fit did not converge |
| `invalid_parameters` | Fit gave non-physical parameters |
| `low_signal` | Peak amplitude below the minimum |
| `no_peak` | No statistically significant peak (or component) in this pixel |
| `skipped` | Excluded before fitting (for example, calibration not accepted) |

## Detection confidence

The program tests every pixel for a real peak. The test gives each pixel a p-value, the columns `detection_p_value` and `detection_q_value` of the exported table. The q-value is the p-value adjusted for the false-discovery rate over the whole map. With many pixels, some would look like peaks by chance. The adjustment takes this into account.

The slider Detection confidence in the group of the quality filters hides the pixels whose q-value is above a limit. It does not refit anything. The seven positions are these.

| Confidence | q-value limit |
|---|---|
| 90% | 0.1 |
| 95% | 0.05 |
| 98% | 0.02 |
| 99% | 0.01 |
| 99.5% | 0.005 |
| 99.9% | 0.001 |
| 99.99% | 0.0001 |

The default is 99%. The summary of the command line counts the pixels at or below the limit 0.01. If a map has no detection data, the slider is disabled. See [Quality filters](09_heatmap_editor.md#quality-filters).

## Warnings about a 1D fit

After a fit, SpectraMap checks the result and lists warnings in the report. An empty list reads "No warnings." The checks are these.

| Warning | When it appears |
|---|---|
| The fit is classified as invalid. | The fit failed its own validity checks. |
| R squared 0.124 is below 0.85. | R² is below 0.85. |
| Peak 1: the FWHM uncertainty is 134% of the width. | The uncertainty of the width is more than 30% of the width. |
| Peak 1: the height is 3.0 times the noise level, below 5. | The height is less than 5 times the noise level. |
| 1 component(s) lie too close to an ROI boundary. | A peak sits near the edge of the region. |

The numbers in the examples change with the fit. The limits are fixed: R² 0.85, relative width uncertainty 0.30, and height to noise 5.0. A warning does not mean that the fit is wrong. It means that you should look at the plot and the residual before you use the numbers.

The noise level for the height test is estimated from the residual with the robust method of the noise estimate in the next section. A smooth misfit, such as a shoulder that no peak describes, does not make it larger. If no usable residual exists, the RMSE is used.



## Statistics of a fit

The report, the summary file and the model comparison use the following statistics. Here N is the number of points in the region, k the number of fitted parameters and RSS the sum of the squared residuals. The formulas agree with the values that the program writes for the tutorial spectrum.

| Statistic | Definition |
|---|---|
| R² | One minus the ratio of RSS to the total sum of squares of the data about its mean. |
| Adjusted R² | 1 − (1 − R²)(N − 1)/(N − k). |
| RSS | The sum of the squared residuals. |
| Normalized RSS | RSS divided by N times the square of the range of the data (the highest minus the lowest value). |
| RMSE | The square root of RSS/N. |
| Reduced chi-squared | RSS/(N − k). The points are not weighted. |
| AIC | N ln(RSS/N) + 2k. |
| AICc | AIC + 2k(k + 1)/(N − k − 1). |
| BIC | N ln(RSS/N) + k ln N. |
| Durbin-Watson | A measure of correlation between neighbouring residuals. A value near 2 means no correlation, and a value well below 2 means that the residual has structure. |
| Noise estimate | The statistic noise_estimate is the robust spread of the residual of the fit: 1.4826 times the median absolute deviation of the residual from its median. The height-to-noise warning and the automatic peak count use another estimate, based on the differences between neighbouring points. For white noise, the variance of y[i+1] − 2y[i] + y[i−1] is six times the noise variance. The median absolute deviation ignores smooth peaks and isolated spikes, so a smooth misfit does not inflate this estimate. |
| Number of parameters | k. |
| Degrees of freedom | N − k. |

Use AIC, AICc and BIC to compare models fitted to the same data. The model with the lower value is preferred, and BIC punishes extra parameters more strongly than AIC. They have no meaning for one fit alone.

For the two-peak fit of the tutorial, N is 61, k is 7 (three values for each peak and one for the baseline) and the degrees of freedom are 54.





## How the automatic peak count decides

In the automatic mode, SpectraMap fits one through five peaks, then adds peaks one at a time. A peak is accepted only if it improves BIC, is significant against the estimated noise, is separable from its neighbours, and removes most of the remaining misfit. The selection stops at the first count that fails. In the manual mode of the workbench, and in the group ROI Peak Fitting of the 1D Plotter, you can choose 1 to 5 peaks.

### The tests

| Test | Rule | Limit |
|---|---|---|
| BIC | The new peak must lower BIC by at least this much. | 10.0 |
| Misfit | The new peak must remove at least this share of the misfit that is left above the noise. | 0.5 |
| Height | The weakest component must be at least this many noise units tall. | 5.0 |
| Significance | Every component height must be at least this many times its uncertainty. | 3.0 |
| Separation | The distance between two neighbouring centres is measured in units of their mean FWHM. Below 0.5 the pair is rejected. From 0.5 to 0.75 the centres must differ by at least 3 standard errors. From 0.75 on, the pair counts as resolved. | 0.5, 0.75, 3.0 |
| Elbow | The improvement of log RSS from adding the peak must be at least this many times the smallest improvement of the larger models. A wrong line shape makes every added peak improve the fit by a similar amount; a real peak is followed by improvements that shrink toward the noise. | 2.0 |
| Residual structure | A Durbin-Watson value below the first limit, or a runs-test z below the second, is evidence that structure is left in the residual. | 1.5, −3.0 |
| Well separated | Peaks at least this many linewidths apart cannot imitate a wrong line shape. The linewidth of a pair is the larger of the two FWHM values. Such a peak is judged by its own evidence (BIC, height against the noise and uncertainty of the height), without the tests of the share of misfit removed and of the elbow. | 1.5 |
| Noise floor | A perfect fit still leaves a residual sum of squares of N times the noise variance. Only the part of RSS above this floor counts as misfit. A model whose RSS is within the factor 1 + 3.5 × √(7.4/N) of the floor already fits to within the noise, and no peak is added. | 3.5 |



### The Status column

The table of the model comparison gives each count one of four statuses.

| Status | Meaning |
|---|---|
| Accepted | The count passed every test. The reason follows. |
| Rejected | A test failed. The reason follows, and the selection stops. |
| Valid | The fit has no excluded components. |
| Excluded | Components were weak, at the edge of the region, narrow or broad. The counts follow. |

A rejection gives the reason with the numbers of the fit. These are the reasons, with example numbers.

| Message | Test |
|---|---|
| BIC improved by only 4.2 (at least 10 needed) | BIC |
| it removes only 31% of the misfit left above the noise (at least 50% needed) | Misfit |
| the weakest component is only 3.1 noise units tall (at least 5 needed) | Height |
| a component height is not statistically significant | Significance |
| two components are only 0.41 FWHM apart (at least 0.5 needed) | Separation |
| two components are 0.60 FWHM apart and their centers differ by only 1.2 standard errors (at least 3 needed) | Separation |

A rejection for the elbow test says that the improvement from adding the peak is not clearly larger than the improvement from larger models.

An excluded candidate reads, for example, "Excluded: 1 weak, 0 edge, 0 narrow, 0 broad".

### Fit confidence

The workbench ends with one line about the confidence in the fit. The first of these conditions that applies decides the line.

| Message | When |
|---|---|
| Fit confidence: unavailable. | The fit did not succeed. |
| Fit confidence: low — one or more components are too broad relative to the selected ROI. | The fit is invalid, and a component is too broad. |
| Fit confidence: low — one or more components failed plausibility checks. | The fit is invalid for another reason. |
| Fit confidence: moderate — strong peak overlap makes individual height and area estimates less certain. | A pair of peaks has an overlap ratio below 0.75. |
| Fit confidence: good — moderate peak overlap is present. | A pair has an overlap ratio below 1.25. |
| Fit confidence: moderate — review diagnostic warnings. | The fit has warnings. |
| Fit confidence: moderate — this is the simplest valid model. Review residuals if a hidden shoulder is expected. | The fit has one peak. |
| Fit confidence: good — components are well separated with no major warnings. | None of the above. |

The overlap ratio of two neighbouring peaks is the distance between their centres divided by the mean of their two FWHM values. It is the same quantity as the separation in the tests above. The result is a recommendation, not a verdict. The table of the model comparison shows every count that was tried, so that you can accept a different one. See [How the automatic mode decides](07_deconvolution_workbench.md#how-the-automatic-mode-decides).

## Uncertainties

The columns with the ending `_error` and the values after the plus-minus sign in the report are one standard deviation, estimated from the fit. The validation experiments check them: their tables report how often the true value lies within two reported standard deviations, in the column coverage_2sigma.

The uncertainties describe the noise of the data under the assumption that the model is right. They do not include a wrong choice of model, a neighbouring peak that the fit window cuts, or a calibration error. Run `spectramap-cli validate` to see how the bias grows when peaks overlap. See [validate: check the analysis](15_command_line.md#validate-check-the-analysis).

In the validation run that is stored in `docs/validation`, the true value lay within two reported standard deviations in 73% of the 375 fits of the synthetic scenarios and in 93% of the 700 fits on measured spectra. For correct uncertainties and normally distributed noise, about 95% would be expected. Read the uncertainties as the effect of noise alone.