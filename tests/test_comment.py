"""Synthetic SPC 0x4B header comment regressions (no instrument data)."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import spc


def write_synthetic(path, comment):
    """Two-point generated-x, floating-y little-endian SPC file."""
    header = struct.pack(
        spc.File.head_str,
        b"\x00", b"\x4b", b"\x00", b"\x80", 2, 10.0, 20.0, 1,
        b"\x00", b"\x00", b"\x00", b"\x00", 0, b"", b"", 0,
        b"", comment, b"", 0, 0, b"\0", b"\0", 0, 1.0, b"",
        0.0, 0, 0.0, b"\0", b"",
    )
    subheader = struct.pack("<cchfffiif4s", b"\0", b"\x80", 0, 0., 0., 0., 2, 0, 0., b"")
    path.write_bytes(header + subheader + struct.pack("<ff", 1.5, -2.0))


class CommentTests(unittest.TestCase):
    def test_formatted_comments(self):
        examples = [
            (b"Synthetic example", "Synthetic example"),
            (b"alpha\x00beta\x00\x00gamma", "alpha beta gamma"),
            (b"  synthetic\t\n  spaces  ", "synthetic spaces"),
            (b"caf\xe9", "caf\u00e9"),
            (b"", ""),
            (b"x" * 130, "x" * 130),
            (b"literal \\x00 text", "literal \\x00 text"),
        ]
        for raw, expected in examples:
            with self.subTest(raw=raw):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "synthetic.spc"
                    write_synthetic(path, raw)
                    before = path.read_bytes()
                    result = spc.File(path)
                    self.assertEqual(result.cmnt, expected)
                    # Raw legacy public attribute stays unchanged, including all header bytes.
                    self.assertEqual(result.fcmnt, str(raw.ljust(130, b"\x00")))
                    np.testing.assert_array_equal(result.x, [10.0, 20.0])
                    np.testing.assert_array_equal(result.sub[0].y, [1.5, -2.0])
                    self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
