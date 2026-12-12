# SpectraMap validation report

SpectraMap 1.0.0; seed 0; full grid.

- python: 3.14.7
- platform: Windows-11-10.0.26200-SP0
- numpy: 2.5.3
- scipy: 1.18.1

Reproduce with `spectramap-cli validate --output-dir <folder> --seed 0`.

## Recovery of an isolated peak against noise

`recovery_vs_noise`

A synthetic 2D Raman map of an isolated A1g-like line with known position, width and height, with the per-pixel axis drift removed by calibration against the silicon line. The rows give how many flake pixels were recovered, the false positives outside the flake, and the position, width and height errors (bias is the median error, rmse the root mean square) as the noise grows. snr is the peak height divided by the noise standard deviation.

![Recovery of an isolated peak against noise](recovery_vs_noise.png)

| noise | snr | calibration_residual_std | flake_pixels | recovered_pixels | false_positive_pixels | recovery_rate | position_bias | position_rmse | fwhm_bias_percent | height_bias_percent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 600 | 0.02234 | 68 | 68 | 0 | 1 | 0.008514 | 0.02306 | -0.03307 | -0.04005 |
| 3 | 200 | 0.02231 | 68 | 68 | 0 | 1 | 0.008479 | 0.02427 | -0.03921 | -0.09008 |
| 10 | 60 | 0.0232 | 68 | 68 | 0 | 1 | 0.01098 | 0.03331 | -0.08878 | -0.2556 |
| 30 | 20 | 0.02776 | 68 | 68 | 0 | 1 | 0.01004 | 0.07095 | -0.1439 | -0.6907 |
| 100 | 6 | 0.06216 | 68 | 1 | 0 | 0.01471 | -0.1922 | 0.1922 | -26.8 | 2.563 |
| 300 | 2 | nan | 68 | 0 | 0 | 0 | nan | nan | nan | nan |

## Bias from a neighbouring line

`overlap_bias`

The same peak with a neighbouring E2g-like line at several distances and with several fit windows (multiplier times the initial FWHM, limited to the region). The width and height biases show how the tail of a neighbour distorts a one-peak fit.

![Bias from a neighbouring line](overlap_bias.png)

| separation | window_multiplier | flake_pixels | recovered_pixels | false_positive_pixels | recovery_rate | position_bias | position_rmse | fwhm_bias_percent | height_bias_percent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | 1.5 | 68 | 68 | 0 | 1 | -0.05778 | 0.05827 | -2.776 | -2.499 |
| 15 | 2 | 68 | 68 | 0 | 1 | -0.06832 | 0.06902 | -6.389 | -3.956 |
| 15 | 3 | 68 | 68 | 0 | 1 | -0.07537 | 0.07591 | -15.01 | -7.111 |
| 20 | 1.5 | 68 | 68 | 0 | 1 | -0.02219 | 0.02362 | -0.7533 | -0.7692 |
| 20 | 2 | 68 | 68 | 0 | 1 | -0.02702 | 0.02786 | -1.845 | -1.189 |
| 20 | 3 | 68 | 68 | 0 | 1 | -0.03285 | 0.03363 | -4.687 | -2.091 |
| 25 | 1.5 | 68 | 68 | 0 | 1 | -0.0101 | 0.0122 | -0.3198 | -0.3519 |
| 25 | 2 | 68 | 68 | 0 | 1 | -0.01249 | 0.01386 | -0.6662 | -0.4826 |
| 25 | 3 | 68 | 68 | 0 | 1 | -0.01491 | 0.01597 | -1.412 | -0.7136 |
| 30 | 1.5 | 68 | 68 | 0 | 1 | -0.004791 | 0.008065 | -0.1577 | -0.2 |
| 30 | 2 | 68 | 68 | 0 | 1 | -0.006195 | 0.008639 | -0.36 | -0.2685 |
| 30 | 3 | 68 | 68 | 0 | 1 | -0.007329 | 0.009422 | -0.6304 | -0.3549 |
| 40 | 1.5 | 68 | 68 | 0 | 1 | -0.0006002 | 0.00618 | -0.06765 | -0.1235 |
| 40 | 2 | 68 | 68 | 0 | 1 | -0.001221 | 0.006162 | -0.1571 | -0.1352 |
| 40 | 3 | 68 | 68 | 0 | 1 | -0.001587 | 0.006264 | -0.2606 | -0.1731 |
| 50 | 1.5 | 68 | 68 | 0 | 1 | 0.0008443 | 0.006067 | -0.0513 | -0.1005 |
| 50 | 2 | 68 | 68 | 0 | 1 | 0.0005188 | 0.006016 | -0.1084 | -0.1007 |
| 50 | 3 | 68 | 68 | 0 | 1 | 0.0003967 | 0.006081 | -0.171 | -0.1231 |
| 75 | 1.5 | 68 | 68 | 0 | 1 | 0.001831 | 0.006201 | -0.04387 | -0.08729 |
| 75 | 2 | 68 | 68 | 0 | 1 | 0.001801 | 0.006198 | -0.08036 | -0.08214 |
| 75 | 3 | 68 | 68 | 0 | 1 | 0.001846 | 0.006315 | -0.118 | -0.09752 |
| 100 | 1.5 | 68 | 68 | 0 | 1 | 0.002085 | 0.006262 | -0.04306 | -0.08506 |
| 100 | 2 | 68 | 68 | 0 | 1 | 0.002106 | 0.006276 | -0.07567 | -0.07906 |
| 100 | 3 | 68 | 68 | 0 | 1 | 0.002182 | 0.006415 | -0.1114 | -0.09316 |

## Accuracy of the axis calibration

`calibration_accuracy`

Residual between the per-pixel axis offset found by the calibration and the true drift, for several drift sizes and strengths of the reference line.

![Accuracy of the axis calibration](calibration_accuracy.png)

| silicon_height | drift_amplitude | snr | pixels | valid_pixels | residual_mean | residual_std | residual_max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3000 | 0.5 | 1000 | 120 | 120 | -0.001786 | 0.02215 | 0.03758 |
| 3000 | 1 | 1000 | 120 | 120 | 0.002118 | 0.02215 | 0.03769 |
| 3000 | 2 | 1000 | 120 | 120 | 0.003357 | 0.02231 | 0.03866 |
| 3000 | 4 | 1000 | 120 | 120 | 0.007231 | 0.02318 | 0.04014 |
| 300 | 0.5 | 100 | 120 | 120 | 0.0009634 | 0.02682 | 0.07347 |
| 300 | 1 | 100 | 120 | 120 | 0.002289 | 0.02534 | 0.05237 |
| 300 | 2 | 100 | 120 | 120 | 0.004716 | 0.02776 | 0.06397 |
| 300 | 4 | 100 | 120 | 120 | 0.005927 | 0.02686 | 0.06132 |
| 100 | 0.5 | 33.33 | 120 | 120 | 0.00292 | 0.04735 | 0.1362 |
| 100 | 1 | 33.33 | 120 | 120 | 0.006758 | 0.05475 | 0.2122 |
| 100 | 2 | 33.33 | 120 | 120 | 0.00693 | 0.05608 | 0.1493 |
| 100 | 4 | 33.33 | 120 | 120 | 0.005247 | 0.05452 | 0.1482 |

## Performance of the peak-evidence test

`detection_performance`

Power (fraction of real peak pixels detected), false discovery proportion and false positive rate at the false-discovery limits q = 0.10 and q = 0.01. Height 0 is pure noise: the power columns are then false detections.

![Performance of the peak-evidence test](detection_performance.png)

| height | noise | snr | repeats | power_q10 | power_q01 | fdp_q10 | fdp_q01 | fpr_q10 | fpr_q01 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 15 | 0 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| 15 | 15 | 1 | 8 | 0.02284 | 0.001202 | 0 | 0 | 0 | 0 |
| 20 | 15 | 1.333 | 8 | 0.256 | 0.007212 | 0.02494 | 0 | 0.01172 | 0 |
| 25 | 15 | 1.667 | 8 | 0.5865 | 0.119 | 0.007861 | 0 | 0.007812 | 0 |
| 30 | 15 | 2 | 8 | 0.7933 | 0.4387 | 0.007421 | 0 | 0.009766 | 0 |
| 40 | 15 | 2.667 | 8 | 0.9712 | 0.9159 | 0.004894 | 0 | 0.007812 | 0 |
| 60 | 15 | 4 | 8 | 0.9988 | 0.9988 | 0.008322 | 0 | 0.01367 | 0 |
| 120 | 15 | 8 | 8 | 1 | 1 | 0.01065 | 0 | 0.01758 | 0 |
| 600 | 15 | 40 | 8 | 1 | 1 | 0.01294 | 0 | 0.02148 | 0 |

## Effect of the minimum R squared

`r_squared_limit`

How many pixels are accepted, and how accurate they are, for several minimum R squared limits at several noise levels.

![Effect of the minimum R squared](r_squared_limit.png)

| noise | snr | minimum_r_squared | flake_pixels | recovered_pixels | false_positive_pixels | recovery_rate | position_bias | position_rmse | fwhm_bias_percent | height_bias_percent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | 20 | 0.85 | 68 | 68 | 0 | 1 | 0.01004 | 0.07095 | -0.1439 | -0.6907 |
| 30 | 20 | 0.6 | 68 | 68 | 0 | 1 | 0.01004 | 0.07095 | -0.1439 | -0.6907 |
| 30 | 20 | 0.4 | 68 | 68 | 0 | 1 | 0.01004 | 0.07095 | -0.1439 | -0.6907 |
| 30 | 20 | 0.2 | 68 | 68 | 0 | 1 | 0.01004 | 0.07095 | -0.1439 | -0.6907 |
| 100 | 6 | 0.85 | 68 | 1 | 0 | 0.01471 | -0.1922 | 0.1922 | -26.8 | 2.563 |
| 100 | 6 | 0.6 | 68 | 67 | 0 | 0.9853 | 0.02189 | 0.2124 | -0.696 | -1.958 |
| 100 | 6 | 0.4 | 68 | 68 | 0 | 1 | 0.02092 | 0.2113 | -0.5616 | -1.964 |
| 100 | 6 | 0.2 | 68 | 68 | 0 | 1 | 0.02092 | 0.2113 | -0.5616 | -1.964 |
| 300 | 2 | 0.85 | 68 | 0 | 0 | 0 | nan | nan | nan | nan |
| 300 | 2 | 0.6 | 68 | 1 | 0 | 0.01471 | 0.9969 | 0.9969 | -79.38 | 87.83 |
| 300 | 2 | 0.4 | 68 | 6 | 0 | 0.08824 | 0.1113 | 0.5982 | -56.05 | 43.4 |
| 300 | 2 | 0.2 | 68 | 15 | 0 | 0.2206 | 0.1085 | 0.7651 | -56.49 | 37.42 |

## 1D scenarios of the measured archive

`scenario_recovery`

Synthetic 1D spectra of the sample types of the measured archive, fitted through the same workflow as spectramap-cli fit1d. reported_center_error is the mean 1 sigma uncertainty reported by the fit and coverage_2sigma is the fraction of repeats whose true error was within twice that value (about 0.95 is expected when the line model is right). PL rows are scored against the composite band, so constant offsets there reflect the single-peak model.

![1D scenarios of the measured archive](scenario_recovery.png)

| scenario | technique | sample | line | noise | snr | true_center | true_fwhm | repeats | failures | center_bias | center_rmse | fwhm_bias_percent | reported_center_error | coverage_2sigma |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raman_si_substrate | raman | si_sio2_substrate | Si | 0.9 | 3333 | 520.7 | 4 | 5 | 0 | -0.0001133 | 0.0003742 | -0.01372 | 0.0004794 | 1 |
| raman_si_substrate | raman | si_sio2_substrate | Si | 3 | 1000 | 520.7 | 4 | 5 | 0 | -0.001165 | 0.00252 | -0.02518 | 0.001591 | 0.6 |
| raman_si_substrate | raman | si_sio2_substrate | Si | 9 | 333.3 | 520.7 | 4 | 5 | 0 | 0.002922 | 0.004944 | -0.1283 | 0.004692 | 1 |
| raman_si_substrate | raman | si_sio2_substrate | Si | 30 | 100 | 520.7 | 4 | 5 | 0 | -0.0002414 | 0.00715 | -0.5569 | 0.01425 | 1 |
| raman_si_substrate | raman | si_sio2_substrate | Si | 90 | 33.33 | 520.7 | 4 | 5 | 0 | 0.01223 | 0.05738 | -0.6538 | 0.04854 | 0.8 |
| raman_hbn_on_sio2 | raman | hbn_on_sio2 | hBN E2g | 0.9 | 888.9 | 1366 | 12 | 5 | 0 | 0.005038 | 0.006246 | -0.01098 | 0.00384 | 0.8 |
| raman_hbn_on_sio2 | raman | hbn_on_sio2 | hBN E2g | 3 | 266.7 | 1366 | 12 | 5 | 0 | 0.0007311 | 0.009843 | -0.02225 | 0.01078 | 1 |
| raman_hbn_on_sio2 | raman | hbn_on_sio2 | hBN E2g | 9 | 88.89 | 1366 | 12 | 5 | 0 | -0.00271 | 0.0331 | 0.292 | 0.03116 | 1 |
| raman_hbn_on_sio2 | raman | hbn_on_sio2 | hBN E2g | 30 | 26.67 | 1366 | 12 | 5 | 0 | 0.01638 | 0.1146 | -2.136 | 0.09979 | 1 |
| raman_hbn_on_sio2 | raman | hbn_on_sio2 | hBN E2g | 90 | 8.889 | 1366 | 12 | 5 | 0 | 0.1045 | 0.3763 | 0.05841 | 0.3194 | 1 |
| raman_hbn_hbn_on_sio2 | raman | hbn_hbn_on_sio2 | hBN E2g | 0.9 | 1778 | 1366 | 10 | 5 | 0 | 0.002388 | 0.002722 | 0.00697 | 0.001854 | 0.8 |
| raman_hbn_hbn_on_sio2 | raman | hbn_hbn_on_sio2 | hBN E2g | 3 | 533.3 | 1366 | 10 | 5 | 0 | -0.0009003 | 0.003953 | -0.02016 | 0.005057 | 1 |
| raman_hbn_hbn_on_sio2 | raman | hbn_hbn_on_sio2 | hBN E2g | 9 | 177.8 | 1366 | 10 | 5 | 0 | -0.005458 | 0.01227 | 0.2267 | 0.01392 | 1 |
| raman_hbn_hbn_on_sio2 | raman | hbn_hbn_on_sio2 | hBN E2g | 30 | 53.33 | 1366 | 10 | 5 | 0 | -0.01962 | 0.06667 | -0.517 | 0.04729 | 0.6 |
| raman_hbn_hbn_on_sio2 | raman | hbn_hbn_on_sio2 | hBN E2g | 90 | 17.78 | 1366 | 10 | 5 | 0 | -0.1018 | 0.188 | -1.259 | 0.134 | 0.8 |
| raman_mos2_on_sio2 | raman | mos2_on_sio2 | MoS2 E2g | 0.9 | 444.4 | 384.5 | 5 | 5 | 0 | 0.003134 | 0.005028 | -0.5518 | 0.004664 | 1 |
| raman_mos2_on_sio2 | raman | mos2_on_sio2 | MoS2 A1g | 0.9 | 666.7 | 404.5 | 5.5 | 5 | 0 | 0.001315 | 0.003506 | 0.1193 | 0.00327 | 1 |
| raman_mos2_on_sio2 | raman | mos2_on_sio2 | MoS2 E2g | 3 | 133.3 | 384.5 | 5 | 5 | 0 | 0.002402 | 0.0138 | -1.206 | 0.01205 | 1 |
| raman_mos2_on_sio2 | raman | mos2_on_sio2 | MoS2 A1g | 3 | 200 | 404.5 | 5.5 | 5 | 0 | 0.001287 | 0.008107 | 0.1623 | 0.008555 | 1 |
| raman_mos2_on_sio2 | raman | mos2_on_sio2 | MoS2 E2g | 9 | 44.44 | 384.5 | 5 | 5 | 0 | 0.04167 | 0.04657 | 0.6325 | 0.03855 | 1 |
| raman_mos2_on_sio2 | raman | mos2_on_sio2 | MoS2 A1g | 9 | 66.67 | 404.5 | 5.5 | 5 | 0 | 0.007251 | 0.04489 | 0.8514 | 0.02703 | 0.6 |
| raman_mos2_on_sio2 | raman | mos2_on_sio2 | MoS2 E2g | 30 | 13.33 | 384.5 | 5 | 5 | 0 | 0.1441 | 0.1992 | -4.805 | 0.1385 | 0.8 |
| raman_mos2_on_sio2 | raman | mos2_on_sio2 | MoS2 A1g | 30 | 20 | 404.5 | 5.5 | 5 | 0 | 0.01937 | 0.08873 | -1.252 | 0.1007 | 1 |
| raman_mos2_on_sio2 | raman | mos2_on_sio2 | MoS2 E2g | 90 | 4.444 | 384.5 | 5 | 5 | 0 | -0.1005 | 0.3449 | -15.14 | 0.3544 | 1 |
| raman_mos2_on_sio2 | raman | mos2_on_sio2 | MoS2 A1g | 90 | 6.667 | 404.5 | 5.5 | 5 | 0 | -0.02764 | 0.2968 | 8.186 | 0.3117 | 1 |
| raman_mos2_on_pdms | raman | mos2_on_pdms | MoS2 E2g | 0.9 | 266.7 | 384.5 | 5 | 5 | 0 | -0.006676 | 0.008659 | 0.2461 | 0.00788 | 0.8 |
| raman_mos2_on_pdms | raman | mos2_on_pdms | MoS2 A1g | 0.9 | 400 | 404.5 | 5.5 | 5 | 0 | -0.001103 | 0.001863 | -0.4543 | 0.005493 | 1 |
| raman_mos2_on_pdms | raman | mos2_on_pdms | MoS2 E2g | 3 | 80 | 384.5 | 5 | 5 | 0 | 0.009746 | 0.02427 | -1.086 | 0.02343 | 1 |
| raman_mos2_on_pdms | raman | mos2_on_pdms | MoS2 A1g | 3 | 120 | 404.5 | 5.5 | 5 | 0 | -0.005798 | 0.01766 | 0.4876 | 0.01645 | 1 |
| raman_mos2_on_pdms | raman | mos2_on_pdms | MoS2 E2g | 9 | 26.67 | 384.5 | 5 | 5 | 0 | 0.0321 | 0.04965 | 0.146 | 0.06764 | 1 |
| raman_mos2_on_pdms | raman | mos2_on_pdms | MoS2 A1g | 9 | 40 | 404.5 | 5.5 | 5 | 0 | 0.02796 | 0.04949 | -2.863 | 0.04643 | 0.8 |
| raman_mos2_on_pdms | raman | mos2_on_pdms | MoS2 E2g | 30 | 8 | 384.5 | 5 | 5 | 0 | -0.03882 | 0.1672 | 1.149 | 0.2267 | 1 |
| raman_mos2_on_pdms | raman | mos2_on_pdms | MoS2 A1g | 30 | 12 | 404.5 | 5.5 | 5 | 0 | 0.115 | 0.1278 | -4.364 | 0.1608 | 1 |
| raman_mos2_on_pdms | raman | mos2_on_pdms | MoS2 E2g | 90 | 2.667 | 384.5 | 5 | 5 | 0 | 3.521 | 9.071 | 103.5 | 0.8914 | 0.4 |
| raman_mos2_on_pdms | raman | mos2_on_pdms | MoS2 A1g | 90 | 4 | 404.5 | 5.5 | 5 | 0 | 0.8896 | 1.557 | 200.3 | 1.234 | 1 |
| raman_pdms_band | raman | mos2_on_pdms | PDMS Si-O-Si | 0.9 | 333.3 | 488 | 18 | 5 | 0 | 0.122 | 0.1222 | 4.798 | 0.04845 | 0 |
| raman_pdms_band | raman | mos2_on_pdms | PDMS Si-O-Si | 3 | 100 | 488 | 18 | 5 | 0 | 0.1104 | 0.1142 | 4.707 | 0.05666 | 0.6 |
| raman_pdms_band | raman | mos2_on_pdms | PDMS Si-O-Si | 9 | 33.33 | 488 | 18 | 5 | 0 | 0.1592 | 0.1633 | 4.276 | 0.107 | 1 |
| raman_pdms_band | raman | mos2_on_pdms | PDMS Si-O-Si | 30 | 10 | 488 | 18 | 5 | 0 | -0.03326 | 0.2036 | 10.13 | 0.3698 | 1 |
| raman_pdms_band | raman | mos2_on_pdms | PDMS Si-O-Si | 90 | 3.333 | 488 | 18 | 5 | 0 | 0.04847 | 1.006 | 20.65 | 1.076 | 1 |
| raman_hbn_on_mos2 | raman | hbn_on_mos2_on_sio2 | MoS2 E2g | 0.9 | 355.6 | 384.5 | 5 | 5 | 0 | 0.005225 | 0.007835 | -0.4551 | 0.005443 | 0.6 |
| raman_hbn_on_mos2 | raman | hbn_on_mos2_on_sio2 | MoS2 A1g | 0.9 | 533.3 | 404.5 | 5.5 | 5 | 0 | 0.002346 | 0.002949 | 0.156 | 0.003815 | 1 |
| raman_hbn_on_mos2 | raman | hbn_on_mos2_on_sio2 | MoS2 E2g | 3 | 106.7 | 384.5 | 5 | 5 | 0 | 0.002038 | 0.01041 | 0.3192 | 0.01574 | 1 |
| raman_hbn_on_mos2 | raman | hbn_on_mos2_on_sio2 | MoS2 A1g | 3 | 160 | 404.5 | 5.5 | 5 | 0 | 0.0001003 | 0.01449 | 0.2748 | 0.01102 | 0.8 |
| raman_hbn_on_mos2 | raman | hbn_on_mos2_on_sio2 | MoS2 E2g | 9 | 35.56 | 384.5 | 5 | 5 | 0 | -0.01241 | 0.06299 | 0.1824 | 0.04914 | 1 |
| raman_hbn_on_mos2 | raman | hbn_on_mos2_on_sio2 | MoS2 A1g | 9 | 53.33 | 404.5 | 5.5 | 5 | 0 | -0.01902 | 0.03964 | 3.026 | 0.03448 | 1 |
| raman_hbn_on_mos2 | raman | hbn_on_mos2_on_sio2 | MoS2 E2g | 30 | 10.67 | 384.5 | 5 | 5 | 0 | 0.2829 | 0.3049 | 1.647 | 0.1636 | 0.8 |
| raman_hbn_on_mos2 | raman | hbn_on_mos2_on_sio2 | MoS2 A1g | 30 | 16 | 404.5 | 5.5 | 5 | 0 | 0.0004871 | 0.09946 | -0.6383 | 0.1105 | 1 |
| raman_hbn_on_mos2 | raman | hbn_on_mos2_on_sio2 | MoS2 E2g | 90 | 3.556 | 384.5 | 5 | 5 | 0 | -0.124 | 0.8067 | -14.2 | 0.4372 | 0.8 |
| raman_hbn_on_mos2 | raman | hbn_on_mos2_on_sio2 | MoS2 A1g | 90 | 5.333 | 404.5 | 5.5 | 5 | 0 | -0.4566 | 0.5995 | 5.012 | 0.4066 | 0.8 |
| raman_hbn_mos2_hbn | raman | hbn_mos2_hbn_on_sio2 | MoS2 E2g | 0.9 | 311.1 | 384.5 | 4.5 | 5 | 0 | -0.0007629 | 0.004472 | -0.3199 | 0.005502 | 1 |
| raman_hbn_mos2_hbn | raman | hbn_mos2_hbn_on_sio2 | MoS2 A1g | 0.9 | 466.7 | 404.5 | 4.95 | 5 | 0 | 0.0004519 | 0.001301 | 0.2734 | 0.003855 | 1 |
| raman_hbn_mos2_hbn | raman | hbn_mos2_hbn_on_sio2 | MoS2 E2g | 3 | 93.33 | 384.5 | 4.5 | 5 | 0 | -0.002207 | 0.01555 | -0.3376 | 0.01816 | 1 |
| raman_hbn_mos2_hbn | raman | hbn_mos2_hbn_on_sio2 | MoS2 A1g | 3 | 140 | 404.5 | 4.95 | 5 | 0 | -0.001938 | 0.01388 | 0.02996 | 0.01269 | 1 |
| raman_hbn_mos2_hbn | raman | hbn_mos2_hbn_on_sio2 | MoS2 E2g | 9 | 31.11 | 384.5 | 4.5 | 5 | 0 | 0.03695 | 0.0482 | -0.4526 | 0.05945 | 1 |
| raman_hbn_mos2_hbn | raman | hbn_mos2_hbn_on_sio2 | MoS2 A1g | 9 | 46.67 | 404.5 | 4.95 | 5 | 0 | -0.02109 | 0.03504 | 0.6669 | 0.04133 | 1 |
| raman_hbn_mos2_hbn | raman | hbn_mos2_hbn_on_sio2 | MoS2 E2g | 30 | 9.333 | 384.5 | 4.5 | 5 | 0 | -0.06566 | 0.1748 | 10.14 | 0.2008 | 1 |
| raman_hbn_mos2_hbn | raman | hbn_mos2_hbn_on_sio2 | MoS2 A1g | 30 | 14 | 404.5 | 4.95 | 5 | 0 | -0.02795 | 0.1286 | -0.7016 | 0.1287 | 1 |
| raman_hbn_mos2_hbn | raman | hbn_mos2_hbn_on_sio2 | MoS2 E2g | 90 | 3.111 | 384.5 | 4.5 | 5 | 0 | 0.1403 | 0.5051 | -18.62 | 0.422 | 0.8 |
| raman_hbn_mos2_hbn | raman | hbn_mos2_hbn_on_sio2 | MoS2 A1g | 90 | 4.667 | 404.5 | 4.95 | 5 | 0 | -0.09177 | 0.369 | 21.07 | 0.365 | 1 |
| pl_mos2 | pl | mos2_on_sio2 | composite | 2.4 | 526.8 | 1.86 | 0.07521 | 5 | 0 | -0.003877 | 0.003877 | 4.799 | 0.0001736 | 0 |
| pl_mos2 | pl | mos2_on_sio2 | composite | 8 | 158 | 1.86 | 0.07521 | 5 | 0 | -0.003901 | 0.003901 | 5.001 | 0.0001766 | 0 |
| pl_mos2 | pl | mos2_on_sio2 | composite | 24 | 52.68 | 1.86 | 0.07521 | 5 | 0 | -0.003875 | 0.003876 | 4.996 | 0.0002066 | 0 |
| pl_mos2 | pl | mos2_on_sio2 | composite | 80 | 15.8 | 1.86 | 0.07521 | 5 | 0 | -0.003748 | 0.003761 | 5.479 | 0.000446 | 0 |
| pl_mos2 | pl | mos2_on_sio2 | composite | 240 | 5.268 | 1.86 | 0.07521 | 5 | 0 | -0.004055 | 0.004241 | 2.457 | 0.001237 | 0 |
| pl_wse2 | pl | wse2_on_sio2 | composite | 2.4 | 662.4 | 1.651 | 0.05006 | 5 | 0 | -0.001747 | 0.001747 | 2.031 | 0.0001306 | 0 |
| pl_wse2 | pl | wse2_on_sio2 | composite | 8 | 198.7 | 1.651 | 0.05006 | 5 | 0 | -0.001752 | 0.001752 | 2.134 | 0.0001319 | 0 |
| pl_wse2 | pl | wse2_on_sio2 | composite | 24 | 66.24 | 1.651 | 0.05006 | 5 | 0 | -0.001702 | 0.001703 | 2.057 | 0.0001564 | 0 |
| pl_wse2 | pl | wse2_on_sio2 | composite | 80 | 19.87 | 1.651 | 0.05006 | 5 | 0 | -0.001776 | 0.001813 | 2.027 | 0.0002851 | 0 |
| pl_wse2 | pl | wse2_on_sio2 | composite | 240 | 6.624 | 1.651 | 0.05006 | 5 | 0 | -0.001731 | 0.001843 | 3.945 | 0.0008136 | 0.4 |
| pl_hbn_mos2_hbn | pl | hbn_mos2_hbn_on_sio2 | composite | 2.4 | 1276 | 1.872 | 0.03667 | 5 | 0 | -0.0007863 | 0.0007863 | -2.155 | 9.444e-05 | 0 |
| pl_hbn_mos2_hbn | pl | hbn_mos2_hbn_on_sio2 | composite | 8 | 382.9 | 1.872 | 0.03667 | 5 | 0 | -0.0007846 | 0.0007848 | -2.181 | 9.503e-05 | 0 |
| pl_hbn_mos2_hbn | pl | hbn_mos2_hbn_on_sio2 | composite | 24 | 127.6 | 1.872 | 0.03667 | 5 | 0 | -0.0007918 | 0.0007923 | -2.177 | 0.0001006 | 0 |
| pl_hbn_mos2_hbn | pl | hbn_mos2_hbn_on_sio2 | composite | 80 | 38.29 | 1.872 | 0.03667 | 5 | 0 | -0.0008745 | 0.0008833 | -2.29 | 0.0001517 | 0 |
| pl_hbn_mos2_hbn | pl | hbn_mos2_hbn_on_sio2 | composite | 240 | 12.76 | 1.872 | 0.03667 | 5 | 0 | -0.0007058 | 0.0007725 | -1.411 | 0.0003767 | 0.4 |

## Resolving an exciton and a trion

`pl_resolution`

Two-peak fits of an exciton and a lower-energy trion (30 percent as high and 10 percent broader) for several separations and linewidths. Errors are fitted minus true, in meV.

![Resolving an exciton and a trion](pl_resolution.png)

| separation_mev | width_mev | separation_over_width | repeats | failures | exciton_bias_mev | exciton_rmse_mev | trion_bias_mev | trion_rmse_mev |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | 30 | 0.5 | 5 | 0 | -0.6584 | 2.657 | -73.05 | 96.56 |
| 15 | 45 | 0.3333 | 5 | 0 | 5.215 | 5.217 | 2.622 | 2.635 |
| 15 | 60 | 0.25 | 5 | 0 | -2.916 | 2.916 | -135 | 135 |
| 15 | 80 | 0.1875 | 5 | 0 | -2.855 | 2.855 | -140 | 140 |
| 20 | 30 | 0.6667 | 5 | 0 | 1.413 | 1.427 | 5.937 | 5.957 |
| 20 | 45 | 0.4444 | 5 | 0 | 4.526 | 4.531 | 5.953 | 5.96 |
| 20 | 60 | 0.3333 | 5 | 0 | 0.7537 | 5.579 | -76.69 | 101.3 |
| 20 | 80 | 0.25 | 5 | 0 | -1.063 | 5.534 | -110.6 | 124 |
| 30 | 30 | 1 | 5 | 0 | -0.6247 | 1.276 | -8.634 | 24.53 |
| 30 | 45 | 0.6667 | 5 | 0 | -0.2449 | 3.438 | -47.7 | 85.77 |
| 30 | 60 | 0.5 | 5 | 0 | 5.432 | 5.441 | 10.7 | 10.71 |
| 30 | 80 | 0.375 | 5 | 0 | -2.726 | 5.823 | -104.7 | 118.8 |
| 40 | 30 | 1.333 | 5 | 0 | -0.237 | 0.2374 | -0.7187 | 0.7395 |
| 40 | 45 | 0.8889 | 5 | 0 | 0.5473 | 0.5582 | 7.466 | 7.472 |
| 40 | 60 | 0.6667 | 5 | 0 | 3.166 | 3.172 | 14.08 | 14.09 |
| 40 | 80 | 0.5 | 5 | 0 | 6.871 | 6.892 | 15.65 | 15.68 |
| 60 | 30 | 2 | 5 | 0 | 0.02219 | 0.03352 | -1.171 | 1.174 |
| 60 | 45 | 1.333 | 5 | 0 | -0.1099 | 0.1172 | -1.58 | 1.586 |
| 60 | 60 | 1 | 5 | 0 | 0.4587 | 0.4614 | 5.204 | 5.241 |
| 60 | 80 | 0.75 | 5 | 0 | 1.926 | 1.938 | 18 | 18.01 |

## Comparison with an independent fit

`independent_comparison`

The fitted peaks compared with a plain scipy least-squares fit of the same points with the same model; the differences should be at numerical precision. The time per pixel of SpectraMap includes the peak-evidence scoring of every pixel, so the two timings are not like for like.

| noise | snr | fitted_pixels | compared_pixels | center_difference_median | center_difference_max | width_difference_median | width_difference_max | spectramap_ms_per_pixel | independent_ms_per_pixel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 200 | 68 | 68 | 6.873e-06 | 1.524e-05 | 1.965e-08 | 5.54e-08 | 4.76 | 0.7989 |
| 30 | 20 | 68 | 68 | 6.743e-06 | 2.006e-05 | 4.748e-07 | 4.261e-06 | 5.225 | 0.9101 |

## Spectra matched to the measured data

`measured_recovery`

Synthetic 1D spectra built from the fitted widths, line height ratios and axis spacing of real measurements, at a range of signal-to-noise values (the shaded band in the figure is the range measured in six real spectra). snr is the line height divided by the noise standard deviation; the fit is the same as in the 1D scenarios.

![Spectra matched to the measured data](measured_recovery.png)

| scenario | technique | sample | line | noise | snr | true_center | true_fwhm | repeats | failures | center_bias | center_rmse | fwhm_bias_percent | reported_center_error | coverage_2sigma |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 E2g | 1400 | 2.857 | 383 | 7.3 | 20 | 0 | -0.2767 | 2.029 | -16.31 | 1.001 | 0.7 |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 A1g | 1400 | 4 | 408.4 | 8.1 | 20 | 0 | -0.056 | 1.262 | 0.0125 | 0.8233 | 0.8 |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 E2g | 933.3 | 4.286 | 383 | 7.3 | 20 | 0 | -0.1513 | 1.041 | 1.48 | 0.7767 | 0.85 |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 A1g | 933.3 | 6 | 408.4 | 8.1 | 20 | 0 | 0.1862 | 0.72 | -0.9686 | 0.6165 | 0.9 |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 E2g | 560 | 7.143 | 383 | 7.3 | 20 | 0 | 0.00267 | 0.4897 | 6.59 | 0.4869 | 0.95 |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 A1g | 560 | 10 | 408.4 | 8.1 | 20 | 0 | -0.02119 | 0.3033 | -0.522 | 0.3485 | 0.95 |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 E2g | 373.3 | 10.71 | 383 | 7.3 | 20 | 0 | 0.1519 | 0.351 | 0.2243 | 0.3186 | 0.9 |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 A1g | 373.3 | 15 | 408.4 | 8.1 | 20 | 0 | 0.002315 | 0.2359 | 0.676 | 0.2383 | 0.9 |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 E2g | 224 | 17.86 | 383 | 7.3 | 20 | 0 | 0.03953 | 0.183 | -1.122 | 0.2036 | 0.95 |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 A1g | 224 | 25 | 408.4 | 8.1 | 20 | 0 | 0.004158 | 0.1273 | -0.3329 | 0.1525 | 1 |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 E2g | 140 | 28.57 | 383 | 7.3 | 20 | 0 | 0.03178 | 0.106 | 0.07751 | 0.1243 | 1 |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 A1g | 140 | 40 | 408.4 | 8.1 | 20 | 0 | 0.02839 | 0.09935 | -0.1894 | 0.09101 | 1 |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 E2g | 70 | 57.14 | 383 | 7.3 | 20 | 0 | -0.01902 | 0.05524 | 0.06517 | 0.05871 | 0.95 |
| measured_mos2_600 | raman | mos2_600_grating | MoS2 A1g | 70 | 80 | 408.4 | 8.1 | 20 | 0 | -0.01051 | 0.04864 | 0.4772 | 0.04396 | 0.9 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 E2g | 1500 | 3.067 | 381.2 | 3.1 | 20 | 0 | -1.198 | 3.594 | 100.8 | 1.675 | 0.75 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 A1g | 1500 | 4 | 406.6 | 3.5 | 20 | 0 | -0.1115 | 0.4867 | -11.37 | 0.3507 | 0.85 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 E2g | 1000 | 4.6 | 381.2 | 3.1 | 20 | 0 | -0.1407 | 0.4396 | 2.884 | 0.3864 | 0.9 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 A1g | 1000 | 6 | 406.6 | 3.5 | 20 | 0 | 0.04023 | 0.3112 | 1.337 | 0.2822 | 0.9 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 E2g | 600 | 7.667 | 381.2 | 3.1 | 20 | 0 | 0.00339 | 0.2005 | 0.5202 | 0.2158 | 1 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 A1g | 600 | 10 | 406.6 | 3.5 | 20 | 0 | 0.003481 | 0.1507 | -1.006 | 0.1608 | 0.95 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 E2g | 400 | 11.5 | 381.2 | 3.1 | 20 | 0 | -0.01142 | 0.1362 | 4.35 | 0.1457 | 1 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 A1g | 400 | 15 | 406.6 | 3.5 | 20 | 0 | 0.02428 | 0.08811 | 0.2246 | 0.11 | 1 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 E2g | 240 | 19.17 | 381.2 | 3.1 | 20 | 0 | 0.01711 | 0.08925 | 1.142 | 0.08339 | 0.95 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 A1g | 240 | 25 | 406.6 | 3.5 | 20 | 0 | 0.0211 | 0.0693 | -0.8139 | 0.06398 | 1 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 E2g | 150 | 30.67 | 381.2 | 3.1 | 20 | 0 | -0.004618 | 0.03812 | 1.402 | 0.05244 | 0.95 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 A1g | 150 | 40 | 406.6 | 3.5 | 20 | 0 | -0.008506 | 0.05005 | -1.032 | 0.03911 | 0.9 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 E2g | 75 | 61.33 | 381.2 | 3.1 | 20 | 0 | -0.002959 | 0.02066 | 0.6386 | 0.02653 | 0.95 |
| measured_mos2_fine | raman | mos2_fine_grating | MoS2 A1g | 75 | 80 | 406.6 | 3.5 | 20 | 0 | 0.0005245 | 0.01529 | -0.02696 | 0.02034 | 0.95 |
| measured_hbn_600 | raman | hbn_600_grating | hBN E2g | 250 | 4 | 1366 | 10.5 | 20 | 0 | -0.06305 | 0.6842 | -3.663 | 0.9699 | 0.95 |
| measured_hbn_600 | raman | hbn_600_grating | hBN E2g | 166.7 | 6 | 1366 | 10.5 | 20 | 0 | 0.06735 | 0.7284 | 8.404 | 0.6721 | 0.9 |
| measured_hbn_600 | raman | hbn_600_grating | hBN E2g | 100 | 10 | 1366 | 10.5 | 20 | 0 | -0.004587 | 0.4067 | -5.374 | 0.4111 | 0.95 |
| measured_hbn_600 | raman | hbn_600_grating | hBN E2g | 66.67 | 15 | 1366 | 10.5 | 20 | 0 | 0.01097 | 0.2661 | 0.1528 | 0.2731 | 0.95 |
| measured_hbn_600 | raman | hbn_600_grating | hBN E2g | 40 | 25 | 1366 | 10.5 | 20 | 0 | -0.02536 | 0.1669 | -0.1732 | 0.1647 | 0.9 |
| measured_hbn_600 | raman | hbn_600_grating | hBN E2g | 25 | 40 | 1366 | 10.5 | 20 | 0 | -0.03699 | 0.0877 | 0.4544 | 0.1041 | 0.95 |
| measured_hbn_600 | raman | hbn_600_grating | hBN E2g | 12.5 | 80 | 1366 | 10.5 | 20 | 0 | 0.01228 | 0.0465 | 0.4773 | 0.05042 | 1 |

## Runtime

`runtime_scaling`

Time for calibration and fitting of a map as its size grows.

![Runtime](runtime_scaling.png)

| size_x | size_y | pixels | calibration_seconds | fit_seconds | ms_per_pixel |
| --- | --- | --- | --- | --- | --- |
| 8 | 6 | 48 | 0.03757 | 0.2235 | 5.438 |
| 16 | 12 | 192 | 0.1181 | 1.069 | 6.182 |
| 32 | 24 | 768 | 0.5924 | 7.583 | 10.65 |
| 64 | 48 | 3072 | 0.6229 | 18.96 | 6.375 |

## Known limitations

- A neighbouring line whose tail overlaps the fit window biases the width and height of a one-peak fit; a narrower fit window reduces the bias.
- The minimum R squared acts as a hidden signal-to-noise cut-off. Lowering it keeps fits of weaker peaks, but fits of very noisy peaks are not reliable even when they are accepted.
- An exciton and a trion that are closer than about one linewidth cannot be separated by a two-peak fit, although the fit reports no failure.
- The reported uncertainties are statistical 1 sigma values from the fit. They do not include the error caused by a line shape that differs from the fitted model.
- A 1D fit of a peak lower than about five times the noise is reported with a warning, but its position and width remain unreliable.

