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
