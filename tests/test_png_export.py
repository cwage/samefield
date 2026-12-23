"""Exercise the optional Linux display-copy script on synthetic 16-bit RGB data."""

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "astrobin-export.sh"


def supported() -> bool:
    commands = ("bash", "convert", "exiftool", "nice", "ionice", "cmp")
    if not sys.platform.startswith("linux") or not all(shutil.which(c) for c in commands):
        return False
    return (
        " Q16 "
        in subprocess.run(
            ["convert", "-version"], text=True, capture_output=True, check=True
        ).stdout
    )


def chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


def png(pixels: np.ndarray, profile: bytes) -> bytes:
    """Embed a fresh ICC profile and text using unfiltered 16-bit PNG scanlines."""
    height, width, _ = pixels.shape
    header = struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0)
    raw = b"".join(b"\0" + row.tobytes() for row in pixels.astype(">u2"))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"iCCP", b"sRGB\0\0" + zlib.compress(profile))
        + chunk(b"tEXt", b"Comment\0private test note")
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


@unittest.skipUnless(supported(), "requires Linux, integer ImageMagick Q16 and ExifTool")
class ExportTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.src = Path(directory.name) / "RGB [master].png"
        self.dest = self.src.with_name("RGB [master]-astrobin.png")
        self.profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        rng = np.random.default_rng(116)
        ramp = np.arange(65536, dtype=np.uint16)
        self.data = np.stack([rng.permutation(ramp) for _ in range(3)], axis=1).reshape(
            256, 256, 3
        )
        self.original = png(self.data, self.profile)
        self.src.write_bytes(self.original)

    def export(self, limit: int) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(SCRIPT), str(self.src)],
            env={**os.environ, "ASTROBIN_MAX_BYTES": str(limit)},
            text=True,
            capture_output=True,
            timeout=60,
        )

    def test_round_all_levels_and_keep_only_profile(self) -> None:
        result = self.export(250000)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLessEqual(self.dest.stat().st_size, 250000)
        with Image.open(self.dest) as copy:
            self.assertEqual(copy.mode, "RGB")
            self.assertEqual(copy.size, (256, 256))
            self.assertEqual(copy.info["icc_profile"], self.profile)
            self.assertNotIn("Comment", copy.info)
            expected = (self.data.astype(np.uint32) + 128) // 257
            np.testing.assert_array_equal(np.asarray(copy), expected)
        self.assertEqual(self.src.read_bytes(), self.original)

    def test_resize_from_master(self) -> None:
        result = self.export(130000)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLessEqual(self.dest.stat().st_size, 130000)
        with Image.open(self.dest) as copy:
            self.assertLess(copy.width, 256)
            self.assertEqual(copy.width, copy.height)
            self.assertEqual(copy.info["icc_profile"], self.profile)
        self.assertEqual(self.src.read_bytes(), self.original)
        self.assertEqual(list(self.src.parent.glob(".astrobin.*")), [])

    def test_already_fits(self) -> None:
        result = self.export(len(self.original))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already fits", result.stdout)
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.src.read_bytes(), self.original)

    def test_bad_limits_and_existing_output(self) -> None:
        self.assertNotEqual(self.export(0).returncode, 0)
        self.dest.write_bytes(b"keep")
        self.assertNotEqual(self.export(250000).returncode, 0)
        self.assertEqual(self.dest.read_bytes(), b"keep")

    def test_rejects_missing_profile_and_transparency(self) -> None:
        Image.new("RGB", (16, 16)).save(self.src)
        self.assertNotEqual(self.export(10).returncode, 0)
        Image.new("RGBA", (16, 16)).save(self.src, icc_profile=self.profile)
        self.assertNotEqual(self.export(10).returncode, 0)
        Image.new("RGB", (16, 16)).save(
            self.src, transparency=(0, 0, 0), icc_profile=self.profile
        )
        self.assertNotEqual(self.export(10).returncode, 0)
        self.assertFalse(self.dest.exists())
