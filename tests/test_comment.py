"""Comment regressions for both supported SPC header versions."""
import struct
from pathlib import Path

import numpy as np
import pytest
import spc


def write_synthetic(path, version, comment):
    """Two-point generated-x, floating-y little-endian SPC file."""
    subheader = struct.pack(
        "<cchfffiif4s", b"\0", b"\x80", 0, 0., 0., 0., 2, 0, 0., b"",
    )
    if version == 0x4B:
        header = struct.pack(
            spc.File.head_str,
            b"\x00", b"\x4b", b"\x00", b"\x80", 2, 10.0, 20.0, 1,
            b"\x00", b"\x00", b"\x00", b"\x00", 0, b"", b"", 0,
            b"", comment, b"", 0, 0, b"\0", b"\0", 0, 1.0, b"",
            0.0, 0, 0.0, b"\0", b"",
        ) + subheader
    else:
        header = struct.pack(
            spc.File.old_head_str,
            b"\0", b"\x4d", 128, 2., 10., 20., b"\0", b"\0", 0,
            b"\0", b"\0", b"\0", b"\0", b"", 0, 1, b"", comment, b"",
            subheader,
        )
    path.write_bytes(header + struct.pack("<ff", 1.5, -2.0))


@pytest.mark.parametrize("version", [0x4B, 0x4D], ids=["new", "old"])
@pytest.mark.parametrize(
    "raw, expected, expected_extra",
    [
        (b"Synthetic example", "Synthetic example", []),
        (b"alpha\x00beta\x00\x00gamma", "alpha", ["beta", "gamma"]),
        (b"\x00\x1b[31m", "", []),
        (b"  synthetic\t\n  spaces  ", "synthetic spaces", []),
        (b"caf\xe9", "caf\u00e9", []),
        (b"", "", []),
        (b"x" * 130, "x" * 130, []),
        (b"literal \\x00 text", "literal \\x00 text", []),
        (b"a\x85b\xa0c", "a\\x85b\xa0c", []),
        (b"a\x1b[31m\x07\x7f\x9bb", "a\\x1b[31m\\x07\\x7f\\x9bb", []),
        (b"alpha\0\xff\x7f", "alpha", []),
        (b"\0  abc\t\r\n def\0\xffbad\0\x7f\0  \t\0tail\0tail",
         "", ["abc def", "tail", "tail"]),
        (b"alpha\0part\x80bad\0next\x1btext\0  valid  \0", "alpha", ["valid"]),
        (b"a\0" + b"b" * 128, "a", ["b" * 128]),
        (b"a\0\v\f\t\r\n\0  b\v\fc ", "a", ["b c"]),
    ],
)
def test_formatted_comments(tmp_path, version, raw, expected, expected_extra):
    path = tmp_path / "synthetic.spc"
    write_synthetic(path, version, raw)
    before = path.read_bytes()
    result = spc.File(path)
    assert result.cmnt == expected
    assert result.cmnt_extra == expected_extra
    if version == 0x4B:
        # Raw legacy public attribute stays unchanged, including all header bytes.
        assert result.fcmnt == str(raw.ljust(130, b"\x00"))
    else:
        # Preserve the old-format attribute's already established first-NUL behavior.
        assert result.ocmnt == raw.split(b"\x00", 1)[0]
    np.testing.assert_array_equal(result.x, [10.0, 20.0])
    np.testing.assert_array_equal(result.sub[0].y, [1.5, -2.0])
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("TS01.SPC", ["yellow glass filter k250, 325nm excitation"]),
        ("KRY3.SPC", ["-1)", "PMT"]),
        ("HENE25.SPC", ["(cm-1)", "cement + Phenanthracene PMDA", "1"]),
        ("BC408_5mmHorizontal.spc", []),
    ],
)
def test_sample_extra_comments(filename, expected):
    path = Path(__file__).parent / "test_data" / filename
    before = path.read_bytes()
    assert spc.File(path).cmnt_extra == expected
    assert path.read_bytes() == before
