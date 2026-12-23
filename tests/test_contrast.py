"""Offline checks for the local contrast transfer and diagnostic measurements."""

import unittest

import numpy as np

from samefield.review.contrast import feature, rings, structure, texture, transfer


class ContrastTest(unittest.TestCase):
    def test_same_gain_on_each_channel_with_feathered_star(self) -> None:
        base = np.array([0.38, 0.12, 0.24], np.float32)[:, None, None]
        before = np.broadcast_to(base, (3, 1, 4)).copy()
        stars = np.array([[0, 0, 0.75, 1]], np.float32)
        weight = 1 - stars
        response = np.array([[1, 0, 1, 1]], np.float32)
        after = before * np.array([1.12, 0.88, 1.03, 1], np.float32)
        result = transfer(before, after, stars, weight, response)
        self.assertEqual(result["changed_pixels"], 3)
        self.assertEqual(result["protected_pixels"], 1)
        after[1, 0, 2] += 0.001
        with self.assertRaisesRegex(ValueError, "RGB"):
            transfer(before, after, stars, weight, response)

    def test_clipping_and_core_guards_are_independent_of_the_saved_mask(self) -> None:
        before = np.full((3, 1, 4), 0.4, np.float32)
        before[:, 0, 0] = 0.03
        before[0, 0, 1] = 0.98
        stars = np.array([[0, 0, 1, 0]], np.float32)
        response = np.zeros_like(stars)
        for i in (0, 1, 2):
            weight = np.array([[0, 0, 0, 1]], np.float32)
            weight[0, i] = 1
            with self.assertRaisesRegex(ValueError, "protected"):
                transfer(before, before * (1 - 0.12 * weight), stars, weight, response)

    def test_fixed_dust_lane_and_flanks_exclude_stars(self) -> None:
        a = np.array([[25, 5, 10, 200, 20, 20], [25, 5, 10, 10, 20, 20]], np.float32)
        b = a.copy()
        b[:, 2:4] -= 1.5
        good = a < 200
        lane = ((2, 0), (0, 0), (4, 0), 2, 2)
        result = feature((a, b), good, lane)
        self.assertEqual(result["separation"], [-7.5, -9.0])
        pct = result["change_pct"]
        assert isinstance(pct, float)
        self.assertAlmostEqual(pct, 20.0)
        good[0] = False
        good[1, 2] = False
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            feature((a, b), good, lane)

    def test_broad_contrast_and_noise_across_a_ramp(self) -> None:
        y, x = np.indices((60, 60), dtype=np.float32)
        ramp = x + 2 * y
        keep = ramp >= 0
        self.assertEqual(structure((ramp, ramp), keep)["rms"], [0, 0])
        signal = ramp.copy()
        signal[24:36, 24:36] += 12
        field = structure((ramp, signal), keep)
        self.assertEqual(field["triples"], 10)
        rms = field["rms"]
        assert isinstance(rms, list)
        np.testing.assert_allclose(rms, [0, np.sqrt(28.8)])
        keep[0, 0] = False
        small = texture((ramp, signal), keep, 1)
        self.assertEqual(small, {"samples": 899, "sigma": [0, 0]})
        self.assertEqual(texture((ramp, ramp), keep, 4)["samples"], 48)
        with self.assertRaises(ValueError):
            texture((ramp, ramp), ~keep, 1)

    def test_artificial_ring_and_changed_star(self) -> None:
        y, x = np.indices((65, 60))
        r = np.hypot(x - 25, y - 30)
        delta = np.where((r > 14) & (r <= 18), -3.5, 0).astype(np.float32)
        center = np.array([[25, 30]], np.int64)
        self.assertEqual(rings(delta, center)["ring_median"], -3.5)
        with self.assertRaisesRegex(ValueError, "aperture"):
            rings(delta, center - 20)
        delta[30, 25] = 1
        with self.assertRaisesRegex(ValueError, "reference star"):
            rings(delta, center)
