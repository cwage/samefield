"""Display range, native crops and preservation of previous outputs."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from samefield.rendering.plates import (
    FLOOR,
    colorize,
    display_frame,
    gray,
    overview,
    residual_image,
    save_plate,
    screen,
    stretch,
    tile,
    window,
)
from samefield.review.crops import cut, offset, square


class Rendering(unittest.TestCase):
    def test_shared_stretch_and_block_means(self) -> None:
        values = np.linspace(-120, 60000, 4000, dtype=np.float32)
        out = stretch(values)
        self.assertTrue(np.all(np.diff(out) >= 0))
        self.assertTrue(0 < out.min() < FLOOR < out.max() <= 1)
        self.assertAlmostEqual(float(stretch(np.zeros(1, np.float32))[0]), FLOOR)
        data = np.zeros((4, 10), dtype=np.float32)
        data[:, [0, -1]] = 60000
        data[0, 5:9] = 240
        expected = gray(np.array([[0, 60]], dtype=np.float32))
        np.testing.assert_array_equal(np.asarray(overview(data)), np.asarray(expected))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "native.png"
            counts = display_frame(data, path)
            self.assertEqual(counts["pixels"], data.size)
            self.assertEqual(counts["black_16bit"], 0)
            with Image.open(path) as image:
                self.assertEqual(image.size, (10, 4))
                np.testing.assert_array_equal(np.asarray(image), np.rint(65535 * stretch(data)))

    def test_fixed_display_scale_and_output_protection(self) -> None:
        a = np.array([[1.0, 0.9, 1.1]], dtype=np.float32)
        left, right = screen(a, 1, 0.2), screen(a + 0.1, 1, 0.2)
        self.assertEqual(left.getpixel((0, 0)), right.getpixel((1, 0)))
        self.assertGreater(right.tobytes()[0], left.tobytes()[0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plate.png"
            save_plate(left, path)
            save_plate(left, path)
            with self.assertRaises(ValueError):
                save_plate(right, path)

    def test_signed_color_scale(self) -> None:
        rgb = np.asarray(colorize(np.array([[-10, 0, 10]], np.float32), 10))[0]
        self.assertGreater(rgb[0, 0], rgb[0, 1])
        self.assertGreater(rgb[2, 1], rgb[2, 0])
        self.assertLess(max(rgb[1]), 50)

    def test_patch_bounds(self) -> None:
        data = np.arange(64, dtype=np.float32).reshape(8, 8)
        self.assertEqual(square(data, (4, 4), 1), (27 + 36) / 2)
        with self.assertRaises(ValueError):
            square(data, (7, 6), 2)
        np.testing.assert_array_equal(tile(data, (2, 3, 4, 2)), data[3:5, 2:6])
        for box in ((-1, 2, 4, 2), (2, 5, 4, 4), (2, 3, 0, 3)):
            with self.assertRaises(ValueError):
                tile(data, box)

    def test_difference_is_centered_and_clipped_only_on_display(self) -> None:
        diff = np.array([[-10, -1, 0, 1, 10]], dtype=np.float32)
        np.testing.assert_array_equal(
            np.asarray(residual_image(diff, 2)), [[0, 64, 128, 191, 255]]
        )
        self.assertEqual(diff[0, 0], -10)
        for span in (0.0, -2.0, float("nan")):
            with self.assertRaises(ValueError):
                residual_image(diff, span)

    def test_match_is_an_integer_crop(self) -> None:
        rng = np.random.default_rng(31)
        stars = rng.uniform(0, 2500, (45, 2)).astype(np.float32)
        shifted = stars[7:] + np.array([-47, 14], dtype=np.float32)
        rng.shuffle(shifted)
        self.assertEqual(offset(stars, shifted), (-47, 14, 38))
        with self.assertRaises(ValueError):
            offset(stars, shifted[:12])
        a = np.arange(144, dtype=np.float32).reshape(12, 12)
        np.testing.assert_array_equal(cut(a, 5, 7, 4, 6), a[4:10, 3:7])
        with self.assertRaises(ValueError):
            cut(a, 1, 2, 6, 6)
        self.assertEqual(window(a, 0, 143).getpixel((0, 0)), 0)
        self.assertEqual(window(a, 0, 143).getpixel((11, 11)), 255)
