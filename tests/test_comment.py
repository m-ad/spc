"""Synthetic comment regressions for both supported SPC header versions."""
import struct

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
    "raw, expected",
    [
        (b"Synthetic example", "Synthetic example"),
        (b"alpha\x00beta\x00\x00gamma", "alpha"),
        (b"\x00\x1b[31m", ""),
        (b"  synthetic\t\n  spaces  ", "synthetic spaces"),
        (b"caf\xe9", "caf\u00e9"),
        (b"", ""),
        (b"x" * 130, "x" * 130),
        (b"literal \\x00 text", "literal \\x00 text"),
        (b"a\x85b\xa0c", "a\\x85b\xa0c"),
        (b"a\x1b[31m\x07\x7f\x9bb", "a\\x1b[31m\\x07\\x7f\\x9bb"),
        (b"alpha\0\xff\x7f", "alpha"),
    ],
)
def test_formatted_comments(tmp_path, version, raw, expected):
    path = tmp_path / "synthetic.spc"
    write_synthetic(path, version, raw)
    before = path.read_bytes()
    result = spc.File(path)
    assert result.cmnt == expected
    if version == 0x4B:
        # Raw legacy public attribute stays unchanged, including all header bytes.
        assert result.fcmnt == str(raw.ljust(130, b"\x00"))
    else:
        # Preserve the old-format attribute's already established first-NUL behavior.
        assert result.ocmnt == raw.split(b"\x00", 1)[0]
    np.testing.assert_array_equal(result.x, [10.0, 20.0])
    np.testing.assert_array_equal(result.sub[0].y, [1.5, -2.0])
    assert path.read_bytes() == before
