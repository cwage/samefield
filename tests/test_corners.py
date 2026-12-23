"""Display-image and catalog tests for star shape across the field."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from math import atan2, degrees, pi, sqrt
from pathlib import Path

import numpy as np
from PIL import Image

from samefield.measurements.corners import Star, summarize

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "corner_stars.py"


class CornerTests(unittest.TestCase):
    def test_radial_and_tangential_ellipses(self) -> None:
        points = [(3, 4), (12, 6), (8, 11), (14, 14)]
        for turn, expected in ((0.0, 1.0), (pi / 2, -1.0)):
            stars = [Star(x, y, 2, 1, atan2(y - 100, x - 100) + turn) for x, y in points]
            regions = summarize((201, 201), stars)
            group = regions["top_left"]
            self.assertEqual(group.count, 4)
            self.assertEqual(group.axis_ratio, 2)
            self.assertEqual(group.elongated_pct, 100)
            assert group.radial_alignment is not None and group.equivalent_fwhm_px is not None
            self.assertAlmostEqual(group.radial_alignment, expected)
            self.assertAlmostEqual(group.equivalent_fwhm_px, 2.35482 * sqrt(2.5), places=4)
            self.assertIsNone(regions["bottom_left"].axis_ratio)
            self.assertEqual(
                sum(v.count for k, v in regions.items() if k.startswith("radius_")), 4
            )

    def test_angles_wrap_modulo_half_a_turn(self) -> None:
        angles = [0.1, 0.1 - pi, 0.1, 0.1 - pi]
        stars = [Star(90 + i, 90, 1.5, 1, angle) for i, angle in enumerate(angles)]
        region = summarize((101, 101), stars)["bottom_right"]
        assert region.angle_deg is not None and region.coherence is not None
        self.assertAlmostEqual(region.angle_deg, degrees(0.1))
        self.assertAlmostEqual(region.coherence, 1)

    def test_sparse_or_round_stars_have_no_angle(self) -> None:
        stars = [Star(50 + i, 50, 1, 1, 0) for i in range(7)]
        stars.append(Star(51, 55, 1.4, 1, 0))
        region = summarize((101, 101), stars)["center"]
        self.assertEqual(region.oriented, 1)
        self.assertIsNone(region.angle_deg)
        self.assertIsNone(region.radial_alignment)
        self.assertIsNone(summarize((20, 20), [])["top_left"].equivalent_fwhm_px)

    def test_invalid_catalogs(self) -> None:
        for star in [Star(1, 2, 0, 1, 0), Star(10, 0, 1, 1, 0), Star(0, 1, 1, 1, np.nan)]:
            with self.assertRaises(ValueError):
                summarize((10, 10), [star])

    def test_display_example_trims_border_and_preserves_coordinates(self) -> None:
        rng = np.random.default_rng(42)
        y, x = np.indices((480, 480))
        data = rng.normal(21, 1.4, x.shape)
        points = [(24, 28), (45, 32), (30, 51), (48, 56), (240, 240)]
        for cx, cy in points:
            data += 125 * np.exp(-0.5 * (((x - cx) / 1.5) ** 2 + (y - cy) ** 2))
        data += 300 * np.exp(-0.5 * ((x - 182) ** 2 + (y - 262) ** 2))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.png"
            catalog = path.with_suffix(".csv")
            image = np.pad(np.clip(data, 0, 255).astype(np.uint8), ((13, 9), (7, 11)))
            Image.fromarray(image).save(path)
            args = [
                sys.executable,
                str(SCRIPT),
                str(path),
                "--trim",
                "8",
                "--catalog",
                str(catalog),
            ]
            run = subprocess.run(args, check=True, capture_output=True, text=True)
            info = json.loads(run.stdout)
            self.assertEqual(info["crop_xywh"], [7, 13, 480, 480])
            self.assertEqual(info["selected"], 5)
            self.assertEqual(info["regions"]["top_left"]["count"], 4)
            self.assertEqual(info["regions"]["center"]["count"], 1)
            with catalog.open() as stream:
                found = {
                    (round(float(r["x"])), round(float(r["y"]))) for r in csv.DictReader(stream)
                }
            self.assertEqual(found, {(cx + 7, cy + 13) for cx, cy in points})
            original = catalog.read_bytes()
            again = subprocess.run(args, capture_output=True)
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual(catalog.read_bytes(), original)
