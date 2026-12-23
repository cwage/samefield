"""Read local monochrome FITS data without inheriting headers in reports."""

from pathlib import Path

import numpy as np
from astropy.io import fits

from samefield._arrays import FULL_SCALE, Array, mono


def read_mono(path: Path, *, full_scale: float = FULL_SCALE) -> Array:
    """Convert physical FITS values to 16-bit equivalent counts without clipping."""
    if not (np.isfinite(full_scale) and full_scale > 0):
        raise ValueError("Full scale must be positive and finite")
    # Opening the local path ourselves keeps the reader offline.
    with path.open("rb") as stream, fits.open(stream, memmap=False) as hdus:
        primary = hdus[0]
        if primary.header.get("NAXIS") != 2:
            raise ValueError("Expected a two-dimensional monochrome FITS primary image")
        image = mono(primary.data)
        if full_scale != FULL_SCALE:
            with np.errstate(over="ignore", invalid="ignore"):
                image = mono(image * np.float32(FULL_SCALE / full_scale))
        return image
