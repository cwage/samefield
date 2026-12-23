"""Recover a common flat-field defect under changes of illumination."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

from samefield.calibration.patterns import compare_patterns, flat_pattern

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "flat_patterns.py"


class FlatPatternTests(unittest.TestCase):
    def setUp(self) -> None:
        y, x = np.mgrid[-1:1:192j, -1:1:224j]
        self.shadow = 1 - 0.06 * np.exp(-((x - 0.16) ** 2 + (y + 0.24) ** 2) / 0.009)
        self.moved = 1 - 0.06 * np.exp(-((x + 0.56) ** 2 + (y - 0.44) ** 2) / 0.009)
        self.gradient = 1 + 0.2 * x + 0.11 * y - 0.16 * (x * x + y * y)

    def test_same_shadow_in_different_light(self) -> None:
        ref = flat_pattern([self.shadow], bin_size=2)
        changed = flat_pattern(
            (800 + k * self.gradient * self.shadow for k in (10000, 20000, 30000)),
            pedestal=800,
            bin_size=2,
        )
        other = flat_pattern([self.moved], bin_size=2)
        self.assertEqual(changed.count, 3)
        self.assertEqual(changed.residual.shape, (96, 112))
        same = compare_patterns(ref, changed, border=4)
        self.assertEqual(same.cells, 88 * 104)
        self.assertGreater(same.scatter_pct, 0.2)
        different = compare_patterns(ref, other, border=4)
        assert same.correlation is not None and different.correlation is not None
        self.assertGreater(same.correlation, 0.99)
        self.assertLess(abs(different.correlation), 0.1)

    def test_partial_bins_and_constant_flat(self) -> None:
        flat = np.ones((43, 45))
        flat[40:, :] = 3
        flat[:, 44:] = 3
        ref = flat_pattern([flat])
        self.assertEqual(ref.residual.shape, (10, 11))
        self.assertEqual(compare_patterns(ref, ref).cells, 110)
        self.assertIsNone(compare_patterns(ref, ref).correlation)

    def test_clipping_uses_the_common_support(self) -> None:
        ref = flat_pattern([np.ones((40, 44))])
        other = flat_pattern([np.ones((40, 44))])
        ref.residual[2, 3] = -0.2
        other.residual[7, 4] = 0.2
        stats = compare_patterns(ref, other)
        self.assertEqual(stats.cells, 108)
        self.assertAlmostEqual(stats.scatter_pct, 0)

    def test_incompatible_and_empty_inputs(self) -> None:
        for inputs in (
            [],
            [self.shadow, self.shadow[:, :-1]],
            [np.zeros((20, 20))],
            [np.ones((19, 40))],
            [np.full((20, 20), np.nan)],
        ):
            with self.assertRaises(ValueError):
                flat_pattern(inputs)
        ref = flat_pattern([self.shadow])
        for other in (
            flat_pattern([self.shadow[:, :-1]]),
            flat_pattern([self.shadow], sigma=2),
        ):
            with self.assertRaises(ValueError):
                compare_patterns(ref, other)
        with self.assertRaises(ValueError):
            compare_patterns(ref, ref, border=24)
        with self.assertRaises(ValueError):
            compare_patterns(ref, ref, clip=0)

    def test_example_omits_paths_and_preserves_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            folders = [Path(tmp) / name for name in ("private-a", "private-b")]
            for folder in folders:
                folder.mkdir()
                fits.writeto(
                    folder / "flat.FIT", (self.shadow * 25000 + 800).astype(np.float32)
                )
            cmd = [
                sys.executable,
                str(SCRIPT),
                *map(str, folders),
                "--pedestal",
                "800",
                "--output",
                str(dest),
            ]
            run = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertNotIn("private-", run.stdout)
            info = json.loads(run.stdout)
            self.assertEqual(info, json.loads((dest / "patterns.json").read_text()))
            self.assertAlmostEqual(info["sets"][1]["correlation"], 1)
            with Image.open(dest / "patterns.png") as sheet:
                self.assertEqual(sheet.mode, "L")
            again = subprocess.run(cmd, capture_output=True)
            self.assertNotEqual(again.returncode, 0)
