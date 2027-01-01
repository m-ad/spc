# spc

![Release version](https://img.shields.io/github/v/release/m-ad/spc?label=release)

The **[SPC file format](https://en.wikipedia.org/wiki/SPC_file_format)** is a file format for storing spectroscopic data.

It can store either single or multiple y-values, and the x-values can either be given explicitly or even spaced x-values can be generated based on initial and final points as well as number of points. In addition the format can store various log data and parameters, as well as various information such as axis labels and scan type.

Note: This is a minimally updated version of Rohan Isaac's original [spc](https://github.com/rohanisaac/spc) package. The original package is no longer easy to install in a modern environments (e.g. managed by `uv`). This repo fixes these issues by using a `pyproject.toml` file and by providing pre-built wheels (see [Releases](https://github.com/m-ad/spc/releases) section).

## Features

1. Extracts header information into object members
2. For each subfile, extract subfile data into `subFile` class objects `sub[0]` (, `sub[1]`, `sub[2]`, ...)
3. Extract x and y values into numpy `ndarray`
4. Attempts to interpret x,y, and z labels, as well as scan type
5. Member functions to output data in text, or plot using `matplotlib`

## Installation

You can install pre-build wheels from the [Release](https://github.com/m-ad/spc/releases) section.
Python 3.10 or newer is required; for older versions use [v0.4.1](https://github.com/m-ad/spc/releases/tag/v0.4.1).

Example quickstart with `uvx`:

```console
uvx --with https://github.com/m-ad/spc/releases/download/v0.5.0/spc-0.5.0-py3-none-any.whl python
```

This will launch an interactive python session with `spc` installed.

In a project, use `uv add` instead:

```console
uv add https://github.com/m-ad/spc/releases/download/v0.5.0/spc-0.5.0-py3-none-any.whl
```

## Usage

From a Python/IPython session or in a script

```python
>>> import spc
>>> f = spc.File('/Desktop/sample.spc')  # read file
x-y(20)  # format string
>>> f.data_txt()  # output data
>>> f.write_file('output.txt')  # write data to file
>>> f.plot()  # plot data
```

Note the format string outputed refers to where data is stored the object, which corresponds to the various ways data can be stored in the spc file format. Items before the `-` means that data is global, after the `-` means the data is in a subFile, and the (n) refers to the number of subfiles.

### Examples

| Format string | Meaning                                                              |
|---------------|----------------------------------------------------------------------|
| x-y(3)        | one global x-data series, 3 corresponding y-data series              |
| -xy(4)        | four subfiles with individual x and y data series                    |
| gx-y(10)      | single global x-data (generated), and 10 corresponding y-data series |

### Accessing data

The object generated is populated with all the data and metadata from the file. The data can be manully accessed using the entry in the table corresponding to the format string outputted.

| format string | x-values                  | y-values                  |
|---------------|---------------------------|---------------------------|
| -xy(n)        | f.sub[0].x ... f.sub[n].x | f.sub[0].y ... f.sub[n].y |
| x-y(n)        | f.x                       | f.sub[0].y ... f.sub[n].y |
| gx-y(n)       | f.x (generated)           | f.sub[0].y ... f.sub[n].y |

Depending on the information stored in the file, there are a number of metadata fields that may be populated. Some commonly used fields are

| metadata            | variable    |
|---------------------|-------------|
| x-label             | f.xlabel    |
| y-label             | f.ylabel    |
| z-label             | f.zlabel    |
| Comment (formatted) | f.cmnt      |
| Printable comment pieces after the first NUL (may be stale leftovers; not reliable metadata) | f.cmnt_extra |
| Comment (raw)       | f.fcmnt     |
| Experiment type     | f.exp_type  |
| Log dictionary      | f.log_dict  |
| Log (remaining)     | f.log_other |

To get a full list of data/metadata stored in the object, you can run `object.__dict__` on the file and subFile objects.

### Functions

| Functions      | Description                           |
|----------------|---------------------------------------|
| f.data_txt()   | Outputs data to stdout                |
| f.debug_info() | Human readable metadata for debugging |
| f.plot()       | Plots data using matplotlib           |
| f.write_file() | Writes data to text file              |

### File versions supported

File versions are given by the second bit in the file, `fversn` in an SPC object. Currently the library supports the following `fversn` bytes.

| fversn | Description      | Support      | Notes                                                            |
|--------|------------------|--------------|------------------------------------------------------------------|
| 0x4B   | New format (LSB) | Good         | z-values are not accounted for in data_txt() and plot() commands |
| 0x4C   | New format (MSB) | None         | need sample file to test                                         |
| 0x4D   | Old format       | Good         |
| 0xCF   | SHIMADZU format  | Very limited | no metadata support, only tested on one file, no specifications  |

## File converter

The file converter can be use to convert files/directories from the terminal.

### CLI: convert.py

```
$ python convert.py --help
usage: convert.py [-h] [-c | -t] filefolder [filefolder ...]

Converts *.spc binary files to text using the spc module

positional arguments:
  filefolder  Input *.spc files or directory

optional arguments:
  -h, --help  show this help message and exit
  -c, --csv   Comma separated output file (.csv) [default]
  -t, --txt   Tab separated output file (.txt)
```

#### Examples

```
Convert file1.spc and file2.spc to file1.txt and file2.txt (tab delimited)
$ python convert.py file1.spc file2.spc -t
Convert the spc files in spc_dir to .csv files
$ python convert.py spc_dir
```

### GUI: convert_gui.py

Uses Tk which is generally included as part of Python standard library.

#### Notes

1. Only works with Python 2.7 right now, need to fix imports for Python 3.x
2. Only works on a single folder at a time.
3. Tkinter sometimes needs to be installed on linux distributions

![Tk based Graphical interface](images/gui.png)

### Notes

- Used format specification from SDK [1]
- Loads entire file into memory
- Data uses variable naming as in SPC.H

### Todo

- ~~Use flag for 16bit and test~~
- Check struct string (`<` vs others, using signed vs. unsigned ints)
- Remove repetitions in sub class
- Remove multiple definitions of flag bits
- Better debug info that works all the time
- Year info for old data
- ~~Fix exponent in 16 bit format~~
- Add labels to ~~plots and~~ text output
- Merge both subFile classes, they are pretty similar

### Legacy (0x4D) Old Format Handling

Old-format (0x4D) SPC files store 32-bit y-values in a non-standard byte order and may omit explicit subfile counts and x-value arrays. This library implements:

1. Automatic Subfile Discovery: Iteratively reads subheaders until they can no longer be parsed. If no valid subheaders are found, a synthetic subfile is constructed from the main header and remaining bytes.
2. Unsigned Reconstruction + Two's Complement: Reassembles each 4-byte y-value using the documented byte swap pattern (bytes 2,1,4,3 order) then converts to signed 32-bit via two's complement for negative intensities.
3. Exponent Scaling: Applies scaling factor 2**(exp - 32) consistent with the new-format 32-bit integer behavior; falls back to global exponent when local subfile exponent is invalid.
4. Generated X Values: If no explicit x-values are present, evenly spaced x-values are generated from first/last and point count.
5. Fallback Synthesis: When parsing yields zero subfiles, the code infers point count from header (`onpts`) or remaining byte length and attempts a single subfile reconstruction.

Limitations:
- The old header date/time fields are not fully decoded (year bits and z-type interleaving unresolved).
- Multi-subfile detection relies on contiguous layout; truncated files may yield fewer subfiles.
- MSB new format (0x4C) remains unimplemented and is distinct from old (0x4D) handling.

If you encounter an old-format file that fails to parse, please open an issue with a sample file excerpt (first 512 bytes) for improvement.
