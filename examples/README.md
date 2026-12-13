# Examples

## Layout

| Folder | Content |
|---|---|
| `synthetic/` | Generated spectra and maps with known truth (see `synthetic/README.md`) |
| `experimental/` | Folders for measured data, one per sample and technique, each with a README to fill in |

## Where measured data goes

| Data | Folder |
|---|---|
| Raman, hBN on SiO2 | `experimental/raman_1d/hbn_on_sio2/` |
| Raman, hBN/hBN on SiO2 | `experimental/raman_1d/hbn_hbn_on_sio2/` |
| Raman, MoS2 on PDMS | `experimental/raman_1d/mos2_on_pdms/` |
| Raman, MoS2 on SiO2 | `experimental/raman_1d/mos2_on_sio2/` |
| Raman, hBN on MoS2 on SiO2 | `experimental/raman_1d/hbn_on_mos2_on_sio2/` |
| Raman, hBN/MoS2/hBN on SiO2 | `experimental/raman_1d/hbn_mos2_hbn_on_sio2/` |
| PL, MoS2 | `experimental/pl_1d/mos2/` |
| PL, WSe2 | `experimental/pl_1d/wse2/` |
| PL, hBN | `experimental/pl_1d/hbn/` |
| 2D Raman map | `experimental/raman_map_2d/mos2_on_sio2/` |
| 2D PL map | `experimental/pl_map_2d/mos2_on_sio2/` |

Regenerate the synthetic data (the measured-data folders are never overwritten):

    spectramap-cli synth examples

## Try the command line

    spectramap-cli fit1d examples/synthetic/raman_1d/mos2_on_sio2.csv --roi 365 425 --peaks 2 --output-dir results/raman_mos2
    spectramap-cli fit1d examples/synthetic/pl_1d/hbn_mos2_hbn_on_sio2.csv --roi 1.74 1.96 --peaks 1 --output-dir results/pl_stack
    spectramap-cli map2d examples/synthetic/raman_map_2d/mos2_on_sio2 --roi 390 420 --reference-position 520.7 --reference-range 505 535 --output-dir results/map --figure-format png --fit-setting local_window_multiplier=1.5

The map command sets `local_window_multiplier=1.5`. By default each peak is fitted in a window of its fitted centre +/- 3 FWHM. Next to the E2g line this window includes the E2g tail, which the single-peak model does not describe, and the fitted A1g width comes out about 4% below the true 5.5 cm-1. A window of +/- 1.5 FWHM keeps the neighbouring line out and recovers the width to within 1%. The peak position is not affected.
