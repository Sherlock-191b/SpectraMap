# Examples

## Layout

| Folder | Content |
|---|---|
| `synthetic/` | Generated spectra and maps with known truth (see `synthetic/README.md`) |
| `experimental/` | Measured Raman and PL spectra and maps (see `experimental/README.md`) |

Regenerate the synthetic data (the measured data is never touched):

    spectramap-cli synth examples

## Try the command line

    spectramap-cli fit1d examples/synthetic/raman_1d/mos2_on_sio2.csv --roi 365 425 --peaks 2 --output-dir results/raman_mos2
    spectramap-cli fit1d examples/synthetic/pl_1d/hbn_mos2_hbn_on_sio2.csv --roi 1.74 1.96 --peaks 1 --output-dir results/pl_stack
    spectramap-cli map2d examples/synthetic/raman_map_2d/mos2_on_sio2 --roi 390 420 --reference-position 520.7 --reference-range 505 535 --output-dir results/map --figure-format png --fit-setting local_window_multiplier=1.5

The map command sets `local_window_multiplier=1.5`. By default each peak is fitted in a window of its fitted centre +/- 3 FWHM. Next to the E2g line this window includes the E2g tail, which the single-peak model does not describe, and the fitted A1g width comes out about 4% below the true 5.5 cm-1. A window of +/- 1.5 FWHM keeps the neighbouring line out and recovers the width to within 1%. The peak position is not affected.

## Try the command line with the measured data

    spectramap-cli fit1d examples/experimental/raman_1d/hbn_on_sio2/hbn_on_sio2_04_532nm_50x_2s_acc20_nd100.txt --roi 1330 1400 --peaks 1 --output-dir results/hbn
    spectramap-cli fit1d examples/experimental/raman_1d/mos2_on_sio2/mos2_on_sio2_01_sample2_bulk_532nm_40mw_nd100_50x_na0p75_2s_acc20.txt --roi 365 430 --peaks 2 --output-dir results/mos2_bulk
    spectramap-cli map2d examples/experimental/raman_map_2d/mos2_on_sio2 --roi 390 420 --reference-position 520.7 --reference-range 505 535 --output-dir results/map_measured --figure-format png --fit-setting local_window_multiplier=1.5

The hBN line is found at 1365.7 cm-1 (FWHM 11.6 cm-1, R squared 0.988). The bulk MoS2 spectrum gives two lines at 378.4 and 403.8 cm-1 (FWHM 3.1 and 3.6 cm-1, R squared 0.988). These positions are on the axis as exported: the silicon line of the bulk MoS2 file lies near 518 cm-1, about 2.6 cm-1 below its nominal 520.7 cm-1, so a calibrated axis would shift the lines up.

The map is calibrated pixel by pixel against the silicon line (offset -3.30 cm-1, spread 0.02 cm-1 over 900 pixels). One line is fitted between 390 and 420 cm-1. It is found in 383 of the 900 pixels, at 406.1 cm-1 on average with a FWHM of 4.4 cm-1. No line was found in 503 pixels, and 14 fits failed or were rejected.
