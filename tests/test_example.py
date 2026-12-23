"""Keep the README's quick-start numbers in step with the synthetic example."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from samefield.fits import read_mono
from samefield.measurements.compare import compare

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "synthetic_pair.py"


class SyntheticPair(unittest.TestCase):
    def test_readme_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "synthetic"
            subprocess.run([sys.executable, str(SCRIPT), str(dest)], check=True)
            stats = compare(
                read_mono(dest / "reference.fits"), read_mono(dest / "candidate.fits")
            )
            # The README quotes about 29% less pixel noise and stars 0.37 px wider.
            self.assertAlmostEqual(100 * (1 - stats["noise_ratio"]), 29, delta=0.5)
            self.assertAlmostEqual(stats["paired_fwhm_change_px"], 0.37, delta=0.005)
            # The generator refuses to overwrite an earlier pair.
            again = subprocess.run(
                [sys.executable, str(SCRIPT), str(dest)], capture_output=True, text=True
            )
            self.assertNotEqual(again.returncode, 0)
