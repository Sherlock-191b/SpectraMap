# Changelog

All notable changes to SpectraMap are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the version
numbers follow [Semantic Versioning](https://semver.org/).

## [1.0.0] - to be dated when the version is tagged

### Added

- Graphical application for 1D spectra: import, region of interest, baseline, fits with Lorentzian, Gaussian and pseudo-Voigt peaks, automatic selection of the number of peaks with a comparison table, diagnostics and export.
- Graphical application for 2D maps: import, calibration of the axis of every pixel, pixel-by-pixel fits, heat maps of position, FWHM, R-squared and fit status, and export.
- Command-line tool `spectramap-cli` for 1D fits, 2D map fits, synthetic data and the validation.
- Synthetic data generators and a validation that writes a report, figures and tables (see `docs/validation`).
- Measured example data: Raman and PL spectra and maps of hBN, MoS2, WSe2 and their stacks in `examples/experimental`, stored byte for byte as exported, with the original file names listed in its README.
- Quality control of the fits, including an R-squared limit and warnings when the residuals still show structure.
- Test suite with 100% statement coverage of the package.
