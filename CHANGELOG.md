# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project follows [Semantic Versioning](https://semver.org/).
Entries before 0.5.0 were reconstructed from the git history.

## [Unreleased]

### Added

- Expose `File.cmnt_extra` for readable, printable ASCII pieces after the first
  comment NUL in both `0x4B` and `0x4D` files. These pieces may be stale leftovers
  and should not be relied on as metadata.

### Fixed

- Format `File.cmnt` as comment text up to the first NUL byte for new-format
  (`0x4B`) and old-format (`0x4D`) files. Normalize ASCII whitespace, preserve
  Latin-1 printable bytes, and escape remaining control characters without
  changing the legacy `fcmnt` and `ocmnt` attributes.

## [0.5.0] - 2026-12-31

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

Changes since 0.4.0, which was published by the original [rohanisaac/spc](https://github.com/rohanisaac/spc) project.

### Added

- Pre-built wheel and source archive on GitHub releases.
- `File.stream_data_txt()`, which writes the data to an open stream.

### Changed

- Packaging moved from `setup.py` to `pyproject.toml`, with a `src/` layout. Python 3.8 or newer is declared as required.
- `write_file()` writes line by line, which is faster for large files.
- New-format files: the exponent for scaling values is taken from the subfile if the `tmulti` (multiple y-values) flag is set, and from the main header otherwise.
- `convert_gui.py` was rewritten with Tkinter, replacing Gooey. It runs on Python 2 only.

### Removed

- `spc.__version__`, `__author__`, `__author_email__` and `__license__`. Use `importlib.metadata.version("spc")` to get the version.

### Fixed

- Some files with floating-point y-values were read as integers, which gave **wrong values without an error**.

## [0.4.0] - 2016-03-06

### Added

- Python 3 support.

[Unreleased]: https://github.com/m-ad/spc/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/m-ad/spc/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/m-ad/spc/compare/0c91593...v0.4.1
[0.4.0]: https://github.com/m-ad/spc/compare/f477db2...0c91593
