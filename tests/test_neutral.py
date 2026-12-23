"""Synthetic checks for identifying stars and checking the color correction."""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("cv2") is None:
    raise unittest.SkipTest("Star masks need the optional stars extra")

from samefield.rendering.star_mask import catalog, linearize, local_field, selection
from samefield.review.neutral import compare, expected, luminance


class NeutralTest(unittest.TestCase):
    def test_shared_compact_peaks_but_no_single_line_or_ridge(self) -> None:
        rng = np.random.default_rng(52)
        ha, sii = rng.normal(0.05, 0.0001, (2, 160, 180)).astype(np.float32)
        yy, xx = np.mgrid[:160, :180]
        for a in (ha, sii):
            a += 0.01 * np.exp(-((xx - 67) ** 2 + (yy - 40) ** 2) / 2)
            a += 0.08 * np.exp(-((xx - 130) ** 2 + (yy - 110) ** 2) / 2)
            a += 0.003 * np.exp(-((yy - 79) ** 2) / 2)
        ha += 0.01 * np.exp(-((xx - 82) ** 2 + (yy - 125) ** 2) / 2)
        stars = catalog(ha, sii)
        found = {(x, y): r for x, y, r in stars.tolist()}
        self.assertGreater(found[130, 110], found[67, 40])
        self.assertNotIn((82, 125), found)
        self.assertFalse(any(y == 79 for x, y in found))
        with self.assertRaisesRegex(ValueError, "grid"):
            catalog(ha, sii[:-1])
        with self.assertRaisesRegex(ValueError, "noise"):
            catalog(ha, np.ones_like(sii))

    def test_soft_mask_no_wrap_or_double_weight(self) -> None:
        star = np.array([[0, 0, 6], [13, 8, 6]], dtype=np.int64)
        mask = selection((9, 14), star)
        self.assertEqual(mask[0, 0], 1)
        self.assertEqual(mask[0, -1], 0)
        self.assertTrue(0 < mask[0, 5] < mask[0, 4] < 1)
        self.assertEqual(mask[0, 6], 0)
        np.testing.assert_array_equal(mask, selection((9, 14), star.repeat(2, axis=0)))
        with self.assertRaises(ValueError):
            selection((8, 14), star)

    def test_diffuse_estimate_excludes_even_bright_centers(self) -> None:
        back = np.full((139, 203), 0.25, np.float32)
        mask = selection(back.shape, np.array([[70, 87, 25], [84, 71, 22]], np.int64))
        stamp = back.copy()
        stamp[mask > 0] = 1
        np.testing.assert_allclose(local_field(stamp, mask), linearize(back), atol=1e-6)
        with self.assertRaises(ValueError):
            local_field(stamp, np.ones_like(stamp))

    def test_keep_luminance_and_underlying_color(self) -> None:
        rng = np.random.default_rng(1)
        colors = rng.uniform(0.15, 0.90, (3, 20, 35)).astype(np.float32)
        background = np.full_like(colors, 0.045)
        background[0] *= 1.7
        mask = np.ones_like(colors[0])
        mask[:4] = 0
        model = expected(colors, background, mask)
        np.testing.assert_allclose(luminance(colors), luminance(model), atol=2e-7)
        self.assertTrue((model[0, 4:] > model[1, 4:]).all())
        np.testing.assert_allclose(model[1, 4:], model[2, 4:])
        np.testing.assert_array_equal(model[:, :4], colors[:, :4])
        np.testing.assert_array_equal(expected(colors, np.ones_like(colors), mask), colors)

    def test_audit_rejects_color_leaks_or_brightness_changes(self) -> None:
        rgb = np.full((3, 4, 5), 0.4, np.float32)
        back = np.full_like(rgb, 0.05)
        mask = np.zeros_like(rgb[0])
        mask[2, 2] = 1
        self.assertEqual(compare(rgb, rgb, back, mask)[2], 0)
        bad = rgb.copy()
        bad[0, 1, 2] = 0.41
        with self.assertRaisesRegex(ValueError, "outside"):
            compare(rgb, bad, back, mask)
        bad = rgb.copy()
        bad[:, 2, 2] += 0.001
        with self.assertRaisesRegex(ValueError, "luminance"):
            compare(rgb, bad, back, mask)
