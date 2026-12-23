"""Write two registered synthetic fields with a known tradeoff in noise and resolution."""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray


def fields() -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Keep star flux fixed while changing the PSF, noise and final linear scale."""
    rng = np.random.default_rng(153)
    height, width = 704, 960
    y, x = np.ogrid[:height, :width]
    radius = np.hypot((x - 510) / 231, (y - 345) / 190)
    cloud = 85 * np.exp(-0.5 * ((radius - 1) / 0.16) ** 2)
    cloud *= 1 + 0.6 * np.sin(x / 62 + y / 85) + 0.25 * np.cos(y / 14 - x / 25)
    sky = 1200 + cloud
    a = sky + rng.normal(0, 14, sky.shape)
    b = sky + rng.normal(0, 10, sky.shape)
    sy, sx = np.mgrid[-12:13, -12:13]
    for row in range(36, height - 30, 44):
        for col in range(36, width - 30, 44):
            i, j = rng.integers(-8, 9, size=2) + (row, col)
            dy, dx = rng.uniform(-0.5, 0.5, size=2)
            flux = rng.uniform(48000, 238000)
            sigma = rng.uniform(1.23, 1.54)
            for image, blur in ((a, sigma), (b, sigma + 0.16)):
                star = np.exp(-0.5 * ((sx - dx) ** 2 + (sy - dy) ** 2) / blur**2)
                image[i - 12 : i + 13, j - 12 : j + 13] += flux * star / star.sum()
    return a.astype(np.float32), (0.5 * b + 450).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="new directory for the two synthetic FITS files"
    )
    dest = parser.parse_args().directory
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in zip(("reference", "candidate"), fields(), strict=True):
        fits.writeto(dest / f"{name}.fits", data)


if __name__ == "__main__":
    main()
