# Measured data

Raman and photoluminescence (PL) data of 2D-material samples, as exported by the instruments. The files are the original exports. Only their names were changed, and the tables below give the original name of every file. The measurement conditions in the new names are those of the original names: laser wavelength, objective, exposure, accumulations, filter setting, grating and centre position. A number without a label in an original name (10, 10pct) is kept as written.

The files are stored without line-ending conversion (see .gitattributes in the repository root), so they are byte for byte what the instruments wrote.

## Raman spectra

One spectrum per file: two columns (spectral axis and intensity), no header row.

| Sample | File | Original name |
|---|---|---|
| hBN on SiO2 | `raman_1d/hbn_on_sio2/hbn_on_sio2_01_532nm_50x_2s_acc20_nd100.txt` | `1_hBN_SiO2_532nm_50x_exp_2sec_acc_20_NDF100.txt` |
| hBN on SiO2 | `raman_1d/hbn_on_sio2/hbn_on_sio2_02_532nm_50x_2s_acc20_nd100.txt` | `1b_hBN_SiO2_532nm_50x_exp_2sec_acc_20_NDF100.txt` |
| hBN on SiO2 | `raman_1d/hbn_on_sio2/hbn_on_sio2_03_532nm_50x_2s_acc20_nd25.txt` | `1c_hBN_SiO2_532nm_50x_exp_2sec_acc_20_NDF25.txt` |
| hBN on SiO2 | `raman_1d/hbn_on_sio2/hbn_on_sio2_04_532nm_50x_2s_acc20_nd100.txt` | `1d_hBN_SiO2_532nm_50x_exp_2sec_acc_20_NDF100.txt` |
| hBN on SiO2 | `raman_1d/hbn_on_sio2/hbn_on_sio2_05_532nm_50x_2s_acc10_nd100.txt` | `1e_hBN_SiO2_532nm_50x_exp_2sec_acc_10_NDF100.txt` |
| hBN on SiO2 | `raman_1d/hbn_on_sio2/hbn_on_sio2_06_532nm_50x_2s_acc10_nd100.txt` | `1f_hBN_SiO2_532nm_50x_exp_2sec_acc_10_NDF100.txt` |
| hBN/hBN on SiO2 | `raman_1d/hbn_hbn_on_sio2/hbn_hbn_on_sio2_01_532nm_50x_2s_acc10_nd100.txt` | `2_hBN_hBN_SiO2_532nm_50x_exp_2sec_acc_10_NDF100.txt` |
| hBN/hBN on SiO2 | `raman_1d/hbn_hbn_on_sio2/hbn_hbn_on_sio2_02_532nm_50x_2s_acc10_nd100.txt` | `2b_hBN_hBN_SiO2_532nm_50x_exp_2sec_acc_10_NDF100.txt` |
| MoS2 on SiO2, bulk | `raman_1d/mos2_on_sio2/mos2_on_sio2_01_sample2_bulk_532nm_40mw_nd100_50x_na0p75_2s_acc20.txt` | `MoS2 on SiO2 sample 2_bulk-532-LASER-40MW_NDF-100PER-OBJ LENS-50X(N.A-0.75)-EXP-2-ACC-20.txt` |
| hBN/MoS2/hBN on SiO2 | `raman_1d/hbn_mos2_hbn_on_sio2/hbn_mos2_hbn_on_sio2_01_532nm_600grating_1450cc_10pct_2sec_20times.txt` | `hBN MoS2 hBN SiO2 1_MoS2_532_600grating_1450cc_10%_2sec_20times.txt` |
| MoS2 on hBN on SiO2, annealed | `raman_1d/mos2_on_hbn_on_sio2/mos2_on_hbn_on_sio2_01_anneal.txt` | `MoS2 hBN SiO2 sample anneal.txt` |

## PL spectra

One spectrum per sample in two files: X (spectral axis) and Y (intensity), one column each. In the application they are read together with "Import Separate X + Y". The samples were assigned from the position of the PL peak: the WSe2 spectrum peaks near 1.63 eV and the MoS2 spectrum near 1.85 eV.

| Sample | File | Original name |
|---|---|---|
| WSe2, X (spectral axis) | `pl_1d/wse2/wse2_pl_x.txt` | `Wavelength.txt` |
| WSe2, Y (intensity) | `pl_1d/wse2/wse2_pl_y.txt` | `Intensity.txt` |
| MoS2, X (spectral axis) | `pl_1d/mos2/mos2_pl_x.txt` | `X data.txt` |
| MoS2, Y (intensity) | `pl_1d/mos2/mos2_pl_y.txt` | `Y data.txt` |

## Maps

Each map is a folder with three files: the header, the spectral axis (1024 values) and the intensities of all pixels. The application finds the three files by their content, so the names do not matter.

| Map | File | Original name |
|---|---|---|
| Raman map, header | `raman_map_2d/mos2_on_sio2/mos2_on_sio2_header.txt` | `1 Export File (Header).txt` |
| Raman map, X-axis | `raman_map_2d/mos2_on_sio2/mos2_on_sio2_x.txt` | `1 Export File (X-Axis).txt` |
| Raman map, Y-data | `raman_map_2d/mos2_on_sio2/mos2_on_sio2_y.txt` | `1 Export File (Y-Axis).txt` |
| PL map, header | `pl_map_2d/mos2_on_sio2/mos2_on_sio2_header.txt` | `MoS2_Header_30x30.txt` |
| PL map, X-axis | `pl_map_2d/mos2_on_sio2/mos2_on_sio2_x.txt` | `MoS2_X_30x30.txt` |
| PL map, Y-data | `pl_map_2d/mos2_on_sio2/mos2_on_sio2_y.txt` | `MoS2_Y_30x30.txt` |
