"""Exercise the installed command on synthetic FITS primary images."""

import base64
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

from samefield.cli import main
from samefield.fits import read_mono
from samefield.measurements.compare import compare
from samefield.measurements.faint import repeatability
from samefield.measurements.skyfit import measure


def stars() -> np.ndarray:
    a = np.random.default_rng(321).normal(950, 7, (451, 449)).astype(np.float32)
    y, x = np.mgrid[-10:11, -10:11]
    stamp = 5200 * np.exp(-0.32 * ((x + 0.13) ** 2 + (y - 0.22) ** 2))
    for i in range(32, 432, 44):
        for j in range(32, 432, 44):
            a[i - 10 : i + 11, j - 10 : j + 11] += stamp
    return a


class Command(unittest.TestCase):
    def test_end_to_end_and_preserve_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = stars()
            b = a / 2 + 450
            b[0, :4] = (-1, 0, 65535, 66000)
            first = root / "local-ref.fits"
            second = root / "local-test.fits"
            header = fits.Header()
            header["OBSERVER"] = "private-observer"
            fits.writeto(first, a / 65535, header)
            fits.writeto(second, b / 65535, header)
            saved = [path.read_bytes() for path in (first, second)]
            output = root / "review"
            args = ["compare", str(first), str(second), "--full-scale", "1", "-o", str(output)]
            process = subprocess.run(
                [str(Path(sys.executable).with_name("samefield")), *args],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(process.stdout, (output / "metrics.json").read_text())
            stats = json.loads(process.stdout)
            self.assertAlmostEqual(stats["flux_scale"], 2, places=4)
            self.assertAlmostEqual(stats["noise_ratio"], 1, places=3)
            self.assertEqual(stats["candidate_at_or_below_black"], 2)
            self.assertEqual(stats["candidate_at_or_above_white"], 2)
            self.assertEqual(stats["candidate_zero_pixels"], 1)
            self.assertGreater(stats["candidate_range_adu_max"], 65535)
            self.assertLess(stats["candidate_range_adu_min"], 0)
            page = (output / "blink.html").read_text(encoding="utf-8")
            for text in (
                str(root),
                first.name,
                second.name,
                "private-observer",
                "<script",
                "http://",
                "https://",
                "<!--",
            ):
                self.assertNotIn(text, page + process.stdout)
            encoded = re.findall('src="data:image/png;base64,([^"]+)"', page)
            self.assertEqual(len(encoded), 4)
            for value in encoded:
                with Image.open(io.BytesIO(base64.b64decode(value, validate=True))) as image:
                    image.verify()
            for name in ("reference", "candidate", "difference", "comparison"):
                with Image.open(output / f"{name}.png") as image:
                    if name != "comparison":
                        self.assertEqual(image.size, (449, 451))
                    if name == "difference":
                        self.assertIn(image.getpixel((200, 200)), (127, 128))
                    image.load()
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exc:
                main(args)
            self.assertIn("already exists", err.getvalue())
            self.assertEqual(exc.exception.code, 2)
            self.assertEqual([path.read_bytes() for path in (first, second)], saved)
            self.assertEqual((output / "metrics.json").read_text(), process.stdout)

    def test_fits_unsigned_and_input_guards(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "uint16.fits"
            pixels = np.array([[0, 123, 32768, 65535]], dtype=np.uint16)
            fits.writeto(path, pixels)
            np.testing.assert_array_equal(read_mono(path), pixels)
            for scale in (0, -1, np.inf, np.nan):
                with self.assertRaises(ValueError):
                    read_mono(path, full_scale=scale)
            cube = Path(folder) / "cube.fits"
            fits.writeto(cube, np.zeros((3, 8, 7)))
            with self.assertRaisesRegex(ValueError, "monochrome"):
                read_mono(cube)
            bad = Path(folder) / "nonfinite.fits"
            fits.writeto(bad, np.array([[np.nan]]))
            with self.assertRaisesRegex(ValueError, "finite"):
                read_mono(bad)
            dest = Path(folder) / "should-not-exist"
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["compare", str(path), str(cube), "-o", str(dest)])
            self.assertFalse(dest.exists())

    def test_reject_bad_pairs(self) -> None:
        a = stars()
        with self.assertRaisesRegex(ValueError, "same shape"):
            compare(a, a[:-1])
        with self.assertRaisesRegex(ValueError, "stars in common"):
            compare(a, a * 0)
        blank = np.full_like(a, 4500)
        with self.assertRaisesRegex(ValueError, "stars in common"):
            compare(blank, blank)

    def test_injected_sky_gradient(self) -> None:
        y, x = np.ogrid[:800, :810]
        rng = np.random.default_rng(34)
        a = rng.normal(500, 2, (800, 810)) + 0.04 * x - 0.03 * y
        a[212:300, 395:580] += 50
        stats = measure(a.astype(np.float32))
        self.assertAlmostEqual(stats["dx"], 0.04, delta=0.001)
        self.assertAlmostEqual(stats["dy"], -0.03, delta=0.001)
        self.assertAlmostEqual(stats["noise"], 2, delta=0.1)

    def test_faint_detail_and_shifted_control(self) -> None:
        grid = np.random.default_rng(17).normal(size=(46, 50)).astype(np.float32)
        stats = repeatability(grid, grid * 2, np.ones_like(grid))
        coefficient = stats["correlation"]
        assert coefficient is not None
        self.assertAlmostEqual(coefficient, 1)
        control = stats["control_correlation"]
        assert control is not None
        self.assertLess(abs(control), 0.15)
        with self.assertRaises(ValueError):
            repeatability(grid, grid, np.zeros_like(grid))
