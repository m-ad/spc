# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project follows [Semantic Versioning](https://semver.org/).

## [0.5.0] - Unreleased

### Changed

- **Breaking:** Python 3.10 or newer is required (previously 3.8).
- The code was modernised with `pyupgrade`.

### Added

- Optional dependency group `plot`, which installs `matplotlib`.

### Fixed

All fixes concern files in the old format (version byte `0x4D`):

- With NumPy 2, files containing negative y-values were loaded without any data and without an error. **If you processed old-format files with 0.4.1, check for empty results.**
- `fnsub`, and the printed format string such as `gx-y(10)`, now count the subfiles actually read. Previously the count could be one too high.
- Truncated files keep all complete subfiles. If no subfile can be read, the library tries to reconstruct one from the main header and the remaining bytes.

## [0.4.1] - 2025-10-27

See the [release page](https://github.com/m-ad/spc/releases/tag/v0.4.1).

[0.5.0]: https://github.com/m-ad/spc/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/m-ad/spc/releases/tag/v0.4.1
