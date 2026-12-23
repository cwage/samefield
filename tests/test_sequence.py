"""Synthetic sequence photometry across dithers, dimming and a pier flip."""

import csv
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from samefield._arrays import Array
from samefield.measurements.sequence import FluxReference

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "sequence_flux.py"


def field(
    factor: float = 1,
    *,
    seed: int = 123,
    hide: int = 0,
    dx: float = 0,
    dy: float = 0,
    sky: float = 900,
    saturated: int = 0,
    scale: float = 1,
) -> Array:
    rng = np.random.default_rng(seed)
    image = np.full((384, 448), sky, dtype=np.float32)
    yy, xx = np.mgrid[-16:17, -16:17]
    for i in range(30):
        row, col = divmod(i, 6)
        x = 53 + 67 * col + rng.uniform(-11, 11) + dx
        y = 52 + 68 * row + rng.uniform(-11, 11) + dy
        x = 224 + scale * (x - 224)
        y = 192 + scale * (y - 192)
        peak = rng.uniform(3500, 16000) * factor
        if i < hide:
            continue
        if i < saturated:
            peak = 80000
        cx, cy = round(x), round(y)
        d2 = (xx + cx - x) ** 2 + (yy + cy - y) ** 2
        image[cy - 16 : cy + 17, cx - 16 : cx + 17] += peak * np.exp(-d2 / 5)
    return image


class SequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reference = FluxReference(field())

    reference: FluxReference

    def test_shift_flip_and_different_sky(self) -> None:
        for flipped in (False, True):
            image = field(0.65, dx=3.3, dy=-1.7, sky=2300)
            if flipped:
                image = image[::-1, ::-1]
            result = self.reference.measure(image)
            self.assertEqual(result.flipped, flipped)
            self.assertEqual(result.apertures, 30)
            self.assertEqual(result.matches, 30)
            self.assertEqual(result.sky, 2300)
            self.assertIsNotNone(result.fwhm)
            assert result.ratio is not None
            self.assertAlmostEqual(result.ratio, 0.65, places=4)

    def test_independent_noise_and_rotation(self) -> None:
        rng = np.random.default_rng(311)
        image = field(0.33, dx=-3.4, dy=2.2)[::-1, ::-1]
        result = self.reference.measure(
            (image + rng.normal(0, 20, image.shape)).astype(np.float32)
        )
        self.assertTrue(result.flipped)
        assert result.ratio is not None
        self.assertAlmostEqual(result.ratio, 0.33, delta=0.004)

    def test_hidden_stars_are_still_measured(self) -> None:
        result = self.reference.measure(field(0.7, hide=17, dx=4, dy=3))
        self.assertEqual(result.matches, 13)
        self.assertEqual(result.apertures, 30)
        assert result.ratio is not None and result.p84 is not None
        self.assertAlmostEqual(result.ratio, 0.0, places=5)
        self.assertAlmostEqual(result.p84, 0.7, places=4)

    def test_saturated_apertures_are_omitted(self) -> None:
        result = self.reference.measure(field(0.9, saturated=5))
        self.assertEqual(result.apertures, 25)
        assert result.ratio is not None
        self.assertAlmostEqual(result.ratio, 0.9, places=4)

    def test_no_support_cannot_produce_a_ratio(self) -> None:
        for image in (
            field(hide=21),
            field(seed=79),
            field(scale=1.03),
            field()[:, ::-1],
            field(0),
        ):
            result = self.reference.measure(image)
            self.assertIsNone(result.ratio)
            self.assertIsNone(result.flipped)

    def test_invalid_frame_and_reference(self) -> None:
        with self.assertRaises(ValueError):
            FluxReference(field(hide=21))
        with self.assertRaises(ValueError):
            self.reference.measure(field()[:-1])
        data = field()
        data[12, 4] = np.nan
        with self.assertRaises(ValueError):
            self.reference.measure(data)

    def test_orientation_ambiguity(self) -> None:
        y, x = np.indices((301, 301))
        r2 = ((x + 30) % 60 - 30) ** 2 + ((y + 30) % 60 - 30) ** 2
        grid = (500 + 7000 * np.exp(-r2 / 5)).astype(np.float32)
        self.assertIsNone(FluxReference(grid).measure(grid).ratio)

    def test_example_checks_settings_and_defaults_to_anonymous_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref, candidate = (Path(tmp) / name for name in ("base.fits", "private.fits"))
            header = fits.Header(
                {
                    "EXPTIME": 60,
                    "GAIN": 100,
                    "OFFSET": 12,
                    "FILTER": "L",
                    "DATE-OBS": "2025-01-01T01:00:00",
                    "PIERSIDE": "WEST",
                }
            )
            fits.writeto(ref, field(), header)
            fits.writeto(candidate, field(0.4)[::-1, ::-1], header)
            cmd = [sys.executable, str(SCRIPT), str(ref), str(candidate)]
            run = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertNotIn("private", run.stdout)
            self.assertNotIn("2025", run.stdout)
            self.assertNotIn("WEST", run.stdout)
            (row,) = csv.DictReader(io.StringIO(run.stdout), delimiter="\t")
            self.assertAlmostEqual(float(row["ratio"]), 0.4, places=5)
            self.assertEqual(row["flipped"], "True")
            labelled = subprocess.run(
                [*cmd, "--include-identifiers"], check=True, capture_output=True, text=True
            )
            self.assertIn("private.fits", labelled.stdout)
            self.assertNotIn(tmp, labelled.stdout)
            fits.setval(candidate, "FILTER", value="R")
            wrong = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(wrong.returncode, 2)
            self.assertIn("FILTER", wrong.stderr)
