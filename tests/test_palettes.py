"""Offline checks for the direct channel assignments and diffuse normalization."""

import unittest

import numpy as np

from samefield.review.palettes import (
    MAPPINGS,
    RGB16,
    TILE,
    check_rgb,
    check_shared,
    color_change,
    limits,
    region,
    white_level,
)


class PaletteTest(unittest.TestCase):
    def test_distinct_sources_and_same_oxygen_twice(self) -> None:
        planes: dict[str, RGB16] = {
            k: np.full((3, 4), v, np.uint16)
            for k, v in (("Ha", 11000), ("SII", 12000), ("OIII", 13000))
        }
        for name, values in (("SHO", [12000, 11000, 13000]), ("HOO", [11000, 13000, 13000])):
            rgb = np.tile(np.array(values, dtype=np.uint16), (3, 4, 1))
            check_rgb(name, rgb, planes)
            for k in range(3):
                changed = rgb.copy()
                changed[0, 0, k] += 1
                with self.assertRaises(ValueError):
                    check_rgb(name, changed, planes)

    def test_float_exports_cannot_change_shared_channels(self) -> None:
        sho = np.arange(18, dtype=np.float32).reshape((3, 2, 3)) / np.float32(20)
        hoo = sho[[1, 2, 2]].copy()
        check_shared(sho, hoo)
        for i in range(3):
            changed = hoo.copy()
            changed[i, 1, 0] += 1e-6
            with self.assertRaises(ValueError):
                check_shared(sho, changed)
        self.assertEqual(MAPPINGS["HOO"][1:], ["OIII", "OIII"])

    def test_stars_and_incomplete_tiles_do_not_drive_the_scale(self) -> None:
        shape = (2 * TILE + 1, 2 * TILE + 3)
        yy, xx = np.indices(shape)
        plane = {"base": 0.25, "dx": 0.001, "dy": -0.0001, "noise": 0.003}
        frame = np.asarray(
            0.05 + plane["base"] + plane["dx"] * xx + plane["dy"] * yy, dtype=np.float32
        )
        full = np.ones(shape, dtype=bool)
        frame[:TILE, :TILE] += 0.2
        full[6, 5] = False
        frame[1::9, 1::9] = 0.95
        frame[-1, :] = 1
        white, n = white_level(frame, plane, full)
        self.assertAlmostEqual(white, 0.05)
        self.assertEqual(n, 3)
        with self.assertRaisesRegex(ValueError, "complete"):
            white_level(frame, plane, np.zeros_like(full))
        with self.assertRaisesRegex(ValueError, "signal"):
            white_level(frame, {**plane, "noise": 0.1}, full)
        frame[10, 10] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid"):
            white_level(frame, plane, full)

    def test_brightness_depends_on_assignment(self) -> None:
        sample = np.array([[[255, 0, 0]]], dtype=np.float32)
        self.assertEqual(region(sample)["median_relative_luminance"], 0.2126)
        self.assertEqual(region(sample[:, :, [1, 0, 2]])["median_relative_luminance"], 0.7152)

    def test_midtone_mask_frozen_across_both_steps(self) -> None:
        old = np.full((400, 400, 3), 100, dtype=np.float32)
        a, b = old.copy(), old.copy()
        a[:, :, 0] += 30
        b[:, :, 0] += 28
        full = np.ones((400, 400), dtype=bool)
        full[:20] = False
        old[20] = 10
        a[21, :, 2] = 250
        b[22, :, 0] = 250
        change = color_change(old, a, b, full)
        self.assertEqual(change["pixels"], 377 * 400)
        self.assertEqual(change["change_oxygen_255"], 30)
        self.assertEqual(change["change_ha_sii_255"], -2)
        self.assertEqual(change["total_change_255"], 28)

    def test_one_channel_limit_is_not_white_or_black(self) -> None:
        a = np.array([[[0, 4, 255], [0, 0, 0], [255, 255, 255]]], dtype=np.float32)
        result = limits(a)
        self.assertEqual(result["black"], 1)
        self.assertEqual(result["white"], 1)
        self.assertEqual(result["zero_rgb"], [2, 1, 1])
        self.assertEqual(result["maximum_rgb"], [1, 1, 2])
        self.assertEqual(result["any_channel_at_zero"], 2)
        self.assertEqual(result["any_channel_at_max"], 2)
