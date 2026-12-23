"""Synthetic gradients, seams and dust features."""

import unittest

import numpy as np

from samefield.calibration.flats import difference, field, ring_stats, shadow
from samefield.calibration.gradients import line_steps, plane, strip, tiles
from samefield.calibration.strips import profile, verify_pair


class Calibration(unittest.TestCase):
    def test_gradient_tiles_omit_partial_cells_and_center_the_grid(self) -> None:
        a = np.arange(18 * 22, dtype=np.float32).reshape(18, 22)
        good = np.ones_like(a, dtype=bool)
        good[1, 1] = False
        x, y, design = tiles(a, a + 4, good, 4)
        self.assertEqual(len(x), 19)
        np.testing.assert_allclose(y - x, 4)
        np.testing.assert_allclose(design[0], [1.0, 7 / 22 - 0.5, 3 / 18 - 0.5])

    def test_same_faint_tiles_measure_both_slopes(self) -> None:
        y, x = np.mgrid[-10:10, -10:10]
        design = np.column_stack([np.ones(x.size), x.ravel() / 20, y.ravel() / 20])
        sky = 3 * np.sin(y.ravel()) * np.cos(x.ravel())
        a = design @ [100.0, 3, -5] + sky
        b = design @ [103.0, -4, 11] + sky
        result = plane(a, b, design, 15)
        old, new = result["reference"], result["candidate"]
        assert isinstance(old, dict) and isinstance(new, dict)
        self.assertAlmostEqual(new["right_minus_left"] - old["right_minus_left"], -7)
        self.assertAlmostEqual(new["bottom_minus_top"] - old["bottom_minus_top"], 16)
        with self.assertRaises(ValueError):
            plane(a, b, np.ones_like(design), 15)

    def test_vertical_strip_ignores_unshared_pixels_and_core(self) -> None:
        field = np.broadcast_to(
            (100 + np.arange(48, dtype=np.float32))[:, None], (48, 32)
        ).copy()
        field[:, 10:22] = 5000
        field[:10, :4] = -1000
        good = field > 0
        stats = strip(field, good, 8)
        self.assertAlmostEqual(float(str(stats["bottom_minus_top"])), 48)
        self.assertAlmostEqual(float(str(stats["residual_rms"])), 0)

    def test_step_in_matched_difference_ignores_missing_edges_and_stars(self) -> None:
        delta = np.zeros((97, 111), dtype=np.float32)
        good = np.ones_like(delta, dtype=bool)
        delta[32:] -= 3
        delta[:, 55:] += 1
        delta[10, 5:12] = 700
        good[:6, :40] = False
        delta[~good] = 200
        rows = line_steps(delta, good)
        cols = line_steps(delta.T, good.T)
        self.assertEqual(rows["line_pairs"], 90)
        self.assertEqual((rows["signed_peak_adu"], rows["second_line_index"]), (-3, 32))
        self.assertEqual((cols["signed_peak_adu"], cols["second_line_index"]), (1, 55))
        with self.assertRaises(ValueError):
            line_steps(delta, ~good)

    def test_ring_recovery(self) -> None:
        y, x = np.mgrid[-410:410, -410:410]
        a = np.full(y.shape, 100, dtype=np.float32)
        b = a.copy()
        a[np.abs(np.hypot(y, x) - 300) < 20] -= 3
        good = a > 0
        info = ring_stats(a, b, good, (410, 410))
        self.assertEqual(info["reference_adu"], -3)
        self.assertEqual(info["candidate_adu"], 0)
        self.assertEqual(info["closer_sectors"], 24)
        good[100, 410] = False
        with self.assertRaises(ValueError):
            ring_stats(a, b, good, (410, 410))

    def test_signed_contrast_and_field_scale(self) -> None:
        self.assertAlmostEqual(difference(95, 100), -5)
        self.assertAlmostEqual(difference(105, 100), 5)
        with self.assertRaises(ValueError):
            difference(0, 0)
        a = np.full((400, 496), 120.0, dtype=np.float32)
        np.testing.assert_allclose(field(a), 0, atol=1e-6)
        a[80:240, 120:280] *= 0.9
        self.assertLess(field(a)[4, 5], 0)
        np.testing.assert_allclose(field(a * 2), field(a))
        # Omit the partial cell on the right from the field statistic.
        a[:, 480:] = 5000
        np.testing.assert_allclose(field(a), field(a[:, :480]))

    def test_ring_and_bright_inversion(self) -> None:
        y, x = np.mgrid[-410:410, -410:410]
        radius = np.hypot(x, y)
        a = np.full(radius.shape, 100, dtype=np.float32)
        take = (radius >= 280) & (radius < 320)
        for level in (95, 100, 105):
            a[take] = level
            self.assertAlmostEqual(shadow(a, (410, 410))["median_pct"], level - 100)

    def test_pair_guard_keeps_negatives_and_real_response_above_unity(self) -> None:
        raw = np.array([[0, 0.5], [0.75, 1]], np.float32)
        dark = np.full_like(raw, 0.25)
        response = np.array([[0.1, 0], [0.25, 1.5]], np.float32)
        sub = raw - dark
        expected = np.array([[-0.25, 0.25], [2, 0.5]], np.float32)
        verify_pair(raw, dark, response, sub, expected)
        with self.assertRaisesRegex(ValueError, "sensor order"):
            verify_pair(raw[::-1], dark, response, sub, expected)
        with self.assertRaisesRegex(ValueError, "correction"):
            verify_pair(raw, dark, response, sub, expected.clip(0, 1))

    def test_strip_tilt_ignores_the_core_and_keeps_residual_curvature_separate(self) -> None:
        field = np.repeat(np.array([97, 99, 101, 103], np.float32), 2)[:, None]
        image = np.tile(field, (1, 12))
        image[:, 2:-2] = 1e5
        tilt = profile(image, 2, 2)
        self.assertAlmostEqual(tilt["slope_pct"], 8)
        self.assertAlmostEqual(tilt["residual_rms_pct"], 0)
        image += np.repeat([1, -1, -1, 1], 2)[:, None]
        curve = profile(image[::-1], 2, 2)
        self.assertAlmostEqual(curve["slope_pct"], -8)
        self.assertAlmostEqual(curve["residual_rms_pct"], 1)
        for width, height in ((0, 2), (2, 3), (7, 2), (2, 4)):
            with self.assertRaises(ValueError):
                profile(image, width, height)
        with self.assertRaises(ValueError):
            profile(np.zeros_like(image), 2, 2)
