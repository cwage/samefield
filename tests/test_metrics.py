"""Numerical regression tests on synthetic fields."""

import unittest

import numpy as np

from samefield.measurements.compare import block_noise, compare, fwhm
from samefield.measurements.faint import contrast, correlation, dark_triples
from samefield.review.tint import compare_color, red_minus_blue


class Measurements(unittest.TestCase):
    def test_half_peak_diameter(self) -> None:
        # Large stars in the stretched image extend beyond a five-pixel radius.
        y, x = np.mgrid[-12:13, -12:13]
        for diameter in (2.4, 7.0, 12.0):
            profile = np.exp(-4 * np.log(2) * (x**2 + y**2) / diameter**2)
            width = fwhm(profile.astype(np.float32), 0.0, 0.0)
            self.assertAlmostEqual(width, diameter, delta=0.06)

    def test_change_only_oxygen(self) -> None:
        # Equal color layers give neutral gray. Keep brightness fixed and
        # check that only the OIII swap accounts for a redder second sample.
        mono = np.full((104, 104), 0.4)
        rgb = np.stack([mono, mono, mono])
        neutral = rgb, mono, mono, mono
        self.assertFalse(red_minus_blue(*neutral).any())
        weak = mono * 0.8
        change = red_minus_blue(rgb, mono, mono, weak) / 510
        warm = np.stack([mono + change, mono, mono - change])
        result = compare_color(neutral, (warm, mono, mono, weak))
        self.assertGreater(result["mean_red_minus_blue_change"], 0)
        self.assertAlmostEqual(
            result["mean_oiii_contribution"], result["mean_red_minus_blue_change"]
        )

    def test_matched_scale_and_position(self) -> None:
        rng = np.random.default_rng(153)
        image = rng.normal(1200, 3, (448, 448))
        y, x = np.mgrid[-10:11, -10:11]
        stamp = 6000 * np.exp(-0.4 * ((x + 0.2) ** 2 + (y - 0.1) ** 2))
        for i in range(32, 432, 44):
            for j in range(32, 432, 44):
                image[i - 10 : i + 11, j - 10 : j + 11] += stamp
        ref = image.astype(np.float32)
        second = ref * 0.5 + 450
        stats = compare(ref, second)
        self.assertEqual(stats["matched_stars"], 100)
        self.assertAlmostEqual(stats["median_offset_px"], 0, places=4)
        self.assertAlmostEqual(stats["flux_scale"], 2, places=4)
        self.assertAlmostEqual(stats["noise_ratio"], 1, places=3)
        self.assertAlmostEqual(stats["block_noise_ratio"], 1, places=3)
        self.assertAlmostEqual(stats["paired_fwhm_change_px"], 0, places=4)
        with self.assertRaisesRegex(ValueError, "offset"):
            compare(ref, np.roll(second, 1, axis=1))

    def test_block_noise(self) -> None:
        rng = np.random.default_rng(177)
        a = rng.normal(500, 16, size=(1025, 1027)).astype(np.float32)
        use = np.ones(a.shape, dtype=bool)
        n, first, second = block_noise(a, 2 * a, use)
        self.assertEqual(n, 256 * 254)
        self.assertAlmostEqual(first, 4, delta=0.10)
        self.assertAlmostEqual(second / first, 2, places=5)

    def test_dark_patches(self) -> None:
        y, x = np.mgrid[:24, :32]
        plane = (40 + 5 * x - 2 * y).astype(np.float32)
        self.assertFalse(contrast(plane).any())
        plane[10, 10] += 2
        self.assertEqual(contrast(plane)[10, 7], 2)
        fraction = np.ones_like(plane)
        self.assertTrue(dark_triples(fraction)[10, 7])
        fraction[10, 13] = 0.9
        self.assertFalse(dark_triples(fraction)[10, 7])
        self.assertFalse(dark_triples(fraction)[0].any())
        self.assertIsNone(correlation(plane, np.zeros_like(plane)))
